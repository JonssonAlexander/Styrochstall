"""Multi-signal bike-share station siting and expansion analysis for Gothenburg."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

EARTH_RADIUS_M = 6_371_000.0
REF_LAT_DEG = 57.7
COS_REF_LAT = float(np.cos(np.radians(REF_LAT_DEG)))
MOLNDAL_DEPOT_LATLON = (57.6573, 12.0054)  # Flöjelbergsgatan 7 B, Mölndal
GBG_BOUNDS = (57.62, 57.81, 11.82, 12.14)  # (lat_min, lat_max, lon_min, lon_max)


@dataclass(frozen=True)
class SitingConfig:
    """Parameters governing candidate scoring and greedy selection."""

    grid_spacing_m: float = 150.0
    min_existing_dist_m: float = 250.0
    max_existing_dist_m: float = 2_500.0
    max_floating_dist_m: float = 3_500.0
    floating_radius_m: float = 200.0
    corridor_sample_step_m: float = 150.0
    corridor_endpoint_skip_m: float = 200.0
    corridor_min_length_m: float = 500.0
    corridor_radius_m: float = 250.0
    stockout_min_dist_m: float = 300.0
    stockout_max_dist_m: float = 900.0
    overflow_radius_m: float = 250.0
    depot_exclude_radius_m: float = 150.0
    min_unique_bikes: int = 3
    min_corridor_score: float = 0.35
    min_candidate_spacing_m: float = 350.0
    top_k: int = 15
    weight_floating: float = 0.45
    weight_corridor: float = 0.35
    weight_stockout: float = 0.20


def equirectangular_xy(
    lat: np.ndarray | float,
    lon: np.ndarray | float,
    ref_lat_deg: float = REF_LAT_DEG,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project WGS84 lat/lon to local planar meters around ``ref_lat_deg``."""

    cos_lat = float(np.cos(np.radians(ref_lat_deg)))
    x = np.radians(np.asarray(lon, dtype=np.float64)) * EARTH_RADIUS_M * cos_lat
    y = np.radians(np.asarray(lat, dtype=np.float64)) * EARTH_RADIUS_M
    return x, y


def xy_to_latlon(
    x: np.ndarray | float,
    y: np.ndarray | float,
    ref_lat_deg: float = REF_LAT_DEG,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inverse projection from local planar meters back to WGS84 lat/lon."""

    cos_lat = float(np.cos(np.radians(ref_lat_deg)))
    lat = np.degrees(np.asarray(y, dtype=np.float64) / EARTH_RADIUS_M)
    lon = np.degrees(np.asarray(x, dtype=np.float64) / (EARTH_RADIUS_M * cos_lat))
    return lat, lon


def _norm_log1p(values: np.ndarray) -> np.ndarray:
    logged = np.log1p(np.maximum(values, 0.0))
    vmax = float(logged.max()) if len(logged) else 0.0
    return logged / vmax if vmax > 0.0 else np.zeros_like(logged)


def _norm_linear(values: np.ndarray) -> np.ndarray:
    arr = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
    vmax = float(arr.max()) if len(arr) else 0.0
    return arr / vmax if vmax > 0.0 else np.zeros_like(arr)


def load_floating_observations(
    parquet_dir: Path,
    fixed_station_ids: Iterable[str],
    tiers: Sequence[str] = ("main", "secondary"),
    exclude_depot: bool = True,
    depot_exclude_radius_m: float = 150.0,
) -> pd.DataFrame:
    """Load out-of-station MAPS bike observations deduplicated per (bike_id, 50m_cell, date)."""

    fixed_set = {str(s) for s in fixed_station_ids}
    lat_min, lat_max, lon_min, lon_max = GBG_BOUNDS
    chunks: List[pd.DataFrame] = []

    for tier in tiers:
        tier_dir = Path(parquet_dir) / "maps_bikes" / tier
        if not tier_dir.exists():
            continue
        for f in sorted(tier_dir.glob("*.parquet")):
            df = pd.read_parquet(f, columns=["snapshot_ts", "bike_id", "station_id", "lat", "lon", "state"])
            st_str = df["station_id"].astype(str)
            state_low = df["state"].fillna("free").astype(str).str.lower()
            mask = (
                (~st_str.isin(fixed_set))
                & (~state_low.isin({"disabled", "reserved"}))
                & df["lat"].between(lat_min, lat_max)
                & df["lon"].between(lon_min, lon_max)
            )
            sub = df.loc[mask, ["snapshot_ts", "bike_id", "lat", "lon"]].copy()
            if not sub.empty:
                chunks.append(sub)

    if not chunks:
        return pd.DataFrame(columns=["bike_id", "lat", "lon", "date", "x", "y"])

    floating = pd.concat(chunks, ignore_index=True)
    floating["bike_id"] = floating["bike_id"].astype(str)
    floating["date"] = pd.to_datetime(floating["snapshot_ts"], utc=True).dt.date

    x, y = equirectangular_xy(floating["lat"].to_numpy(), floating["lon"].to_numpy())
    floating["x"] = x
    floating["y"] = y

    if exclude_depot:
        dx, dy = equirectangular_xy(MOLNDAL_DEPOT_LATLON[0], MOLNDAL_DEPOT_LATLON[1])
        dist_depot = np.hypot(x - dx, y - dy)
        floating = floating.loc[dist_depot > depot_exclude_radius_m].copy()

    # Deduplicate to one observation per (bike_id, 50m cell, date) for fast exact unique-bike counting
    floating["cx"] = np.round(floating["x"] / 50.0).astype(np.int64)
    floating["cy"] = np.round(floating["y"] / 50.0).astype(np.int64)
    dedup = (
        floating.groupby(["bike_id", "cx", "cy", "date"], as_index=False)
        .agg(lat=("lat", "median"), lon=("lon", "median"), x=("x", "median"), y=("y", "median"))
    )
    return dedup[["bike_id", "lat", "lon", "date", "x", "y"]].reset_index(drop=True)


def _build_candidate_grid(
    stations: pd.DataFrame,
    floating: pd.DataFrame,
    cfg: SitingConfig,
) -> pd.DataFrame:
    sx, sy = equirectangular_xy(stations["lat"].to_numpy(), stations["lon"].to_numpy())
    st_tree = cKDTree(np.column_stack([sx, sy]))

    pad = 1_500.0
    xs = np.arange(sx.min() - pad, sx.max() + pad + cfg.grid_spacing_m, cfg.grid_spacing_m)
    ys = np.arange(sy.min() - pad, sy.max() + pad + cfg.grid_spacing_m, cfg.grid_spacing_m)
    gx, gy = np.meshgrid(xs, ys)
    cand_x = gx.ravel()
    cand_y = gy.ravel()

    dists, _ = st_tree.query(np.column_stack([cand_x, cand_y]))
    keep = (dists >= cfg.min_existing_dist_m) & (dists <= cfg.max_existing_dist_m)
    cand_x = cand_x[keep]
    cand_y = cand_y[keep]

    # Also include centroids of floating-bike 200m cells beyond max_existing_dist_m (up to max_floating_dist_m)
    if not floating.empty:
        fl_xy = np.column_stack([floating["x"].to_numpy(), floating["y"].to_numpy()])
        fl_d, _ = st_tree.query(fl_xy)
        far_mask = (fl_d > cfg.max_existing_dist_m) & (fl_d <= cfg.max_floating_dist_m)
        if bool(far_mask.any()):
            far = floating.loc[far_mask].copy()
            far["hx"] = np.round(far["x"] / 200.0).astype(np.int64)
            far["hy"] = np.round(far["y"] / 200.0).astype(np.int64)
            hotspots = (
                far.groupby(["hx", "hy"], as_index=False)
                .agg(x=("x", "median"), y=("y", "median"), n=("bike_id", "nunique"))
            )
            hotspots = hotspots.loc[hotspots["n"] >= cfg.min_unique_bikes]
            if not hotspots.empty:
                cand_x = np.concatenate([cand_x, hotspots["x"].to_numpy()])
                cand_y = np.concatenate([cand_y, hotspots["y"].to_numpy()])

    cand_lat, cand_lon = xy_to_latlon(cand_x, cand_y)
    d_near, idx_near = st_tree.query(np.column_stack([cand_x, cand_y]))

    names = stations["name"].fillna(stations["station_id"]).astype(str).to_numpy()
    sids = stations["station_id"].astype(str).to_numpy()

    return pd.DataFrame(
        {
            "lat": cand_lat,
            "lon": cand_lon,
            "x": cand_x,
            "y": cand_y,
            "nearest_station_id": sids[idx_near],
            "nearest_station_name": names[idx_near],
            "nearest_station_dist_m": d_near,
        }
    )


def _compute_floating_signal(
    candidates: pd.DataFrame,
    floating: pd.DataFrame,
    radius_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(candidates)
    if floating.empty or n == 0:
        return np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.float64)

    fl_xy = np.column_stack([floating["x"].to_numpy(), floating["y"].to_numpy()])
    fl_tree = cKDTree(fl_xy)
    cand_xy = np.column_stack([candidates["x"].to_numpy(), candidates["y"].to_numpy()])

    # Map bike_id and date to compact ints for fast unique counting
    bike_codes = pd.Categorical(floating["bike_id"]).codes
    day_codes = pd.Categorical(floating["date"]).codes

    neighbors = fl_tree.query_ball_point(cand_xy, r=radius_m)
    unique_bikes = np.zeros(n, dtype=np.int32)
    unique_days = np.zeros(n, dtype=np.int32)

    for i, idxs in enumerate(neighbors):
        if not idxs:
            continue
        arr = np.asarray(idxs, dtype=np.int64)
        unique_bikes[i] = int(np.unique(bike_codes[arr]).size)
        unique_days[i] = int(np.unique(day_codes[arr]).size)

    return unique_bikes, unique_days, _norm_log1p(unique_bikes.astype(np.float64))


def _compute_corridor_signal(
    candidates: pd.DataFrame,
    stations: pd.DataFrame,
    edges: Optional[pd.DataFrame],
    cfg: SitingConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(candidates)
    if edges is None or edges.empty or n == 0:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)

    sx, sy = equirectangular_xy(stations["lat"].to_numpy(), stations["lon"].to_numpy())
    coord_map = {str(sid): (float(x), float(y)) for sid, x, y in zip(stations["station_id"], sx, sy)}

    sample_xs: List[np.ndarray] = []
    sample_ys: List[np.ndarray] = []
    sample_ws: List[np.ndarray] = []

    for orig, dest, weight in zip(
        edges["origin_station_id"].astype(str),
        edges["destination_station_id"].astype(str),
        edges["trip_count"].astype(float),
    ):
        if orig == dest or weight <= 0:
            continue
        p0 = coord_map.get(orig)
        p1 = coord_map.get(dest)
        if p0 is None or p1 is None:
            continue
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = float(np.hypot(dx, dy))
        if length < cfg.corridor_min_length_m:
            continue
        t_min = cfg.corridor_endpoint_skip_m / length
        t_max = 1.0 - t_min
        if t_min >= t_max:
            continue
        n_steps = max(2, int(np.ceil((t_max - t_min) * length / cfg.corridor_sample_step_m)) + 1)
        ts = np.linspace(t_min, t_max, n_steps)
        sample_xs.append(p0[0] + ts * dx)
        sample_ys.append(p0[1] + ts * dy)
        # Weight each sampled segment point so closer pairs don't get double-counted disproportionately per cell
        sample_ws.append(np.full(n_steps, weight, dtype=np.float64))

    if not sample_xs:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)

    px = np.concatenate(sample_xs)
    py = np.concatenate(sample_ys)
    pw = np.concatenate(sample_ws)
    p_tree = cKDTree(np.column_stack([px, py]))
    cand_xy = np.column_stack([candidates["x"].to_numpy(), candidates["y"].to_numpy()])

    # Build edge index per sample so each OD pair contributes its trip_count at most ONCE per candidate cell
    edge_ids = np.concatenate(
        [np.full(len(arr), eid, dtype=np.int32) for eid, arr in enumerate(sample_xs)]
    )
    edge_weights = np.asarray([arr[0] for arr in sample_ws], dtype=np.float64)

    neighbors = p_tree.query_ball_point(cand_xy, r=cfg.corridor_radius_m)
    corridor_flow = np.zeros(n, dtype=np.float64)
    for i, idxs in enumerate(neighbors):
        if not idxs:
            continue
        unique_e = np.unique(edge_ids[idxs])
        corridor_flow[i] = float(edge_weights[unique_e].sum())

    return corridor_flow, _norm_log1p(corridor_flow)


def _station_stockout_metrics(
    stations: pd.DataFrame,
    stockout_probs: Optional[pd.DataFrame],
    downtime: Optional[pd.DataFrame],
) -> Tuple[np.ndarray, np.ndarray]:
    sids = stations["station_id"].astype(str)
    peak_map: dict[str, float] = {}
    down_map: dict[str, float] = {}

    if stockout_probs is not None and not stockout_probs.empty:
        sp = stockout_probs.copy()
        if "scenario" in sp.columns and (sp["scenario"] == "demand_only").any():
            sp = sp.loc[sp["scenario"] == "demand_only"]
        sp["station_id"] = sp["station_id"].astype(str)
        peak_map = sp.groupby("station_id")["stockout_probability"].max().to_dict()

    if downtime is not None and not downtime.empty:
        dt = downtime.copy()
        if "scenario" in dt.columns and (dt["scenario"] == "demand_only").any():
            dt = dt.loc[dt["scenario"] == "demand_only"]
        dt["station_id"] = dt["station_id"].astype(str)
        down_map = dt.groupby("station_id")["stockout_fraction"].mean().to_dict()

    peak_arr = np.asarray([float(peak_map.get(sid, 0.0)) for sid in sids], dtype=np.float64)
    down_arr = np.asarray([float(down_map.get(sid, 0.0)) for sid in sids], dtype=np.float64)
    return peak_arr, down_arr


def _compute_stockout_signal(
    candidates: pd.DataFrame,
    stations: pd.DataFrame,
    stockout_probs: Optional[pd.DataFrame],
    downtime: Optional[pd.DataFrame],
    cfg: SitingConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(candidates)
    if n == 0 or stations.empty:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)

    peak_arr, _ = _station_stockout_metrics(stations, stockout_probs, downtime)
    if "capacity" in stations.columns:
        active_mask = stations["capacity"].fillna(0).to_numpy(dtype=np.float64) > 0
        peak_arr = np.where(active_mask, peak_arr, 0.0)
    if peak_arr.max() <= 0:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)

    sx, sy = equirectangular_xy(stations["lat"].to_numpy(), stations["lon"].to_numpy())
    st_tree = cKDTree(np.column_stack([sx, sy]))
    cand_xy = np.column_stack([candidates["x"].to_numpy(), candidates["y"].to_numpy()])

    neighbors = st_tree.query_ball_point(cand_xy, r=cfg.stockout_max_dist_m)
    pressure = np.zeros(n, dtype=np.float64)
    for i, idxs in enumerate(neighbors):
        if not idxs:
            continue
        arr = np.asarray(idxs, dtype=np.int64)
        dists = np.hypot(sx[arr] - cand_xy[i, 0], sy[arr] - cand_xy[i, 1])
        dists = np.maximum(dists, cfg.stockout_min_dist_m)
        pressure[i] = float(np.sum(peak_arr[arr] / (dists / cfg.stockout_min_dist_m)))

    return pressure, _norm_linear(pressure)


def select_top_candidates(
    candidates: pd.DataFrame,
    top_k: int = 15,
    min_spacing_m: float = 350.0,
) -> pd.DataFrame:
    """Greedily select top non-overlapping candidates separated by at least ``min_spacing_m``."""

    df = candidates.sort_values("need_score", ascending=False).copy().reset_index(drop=True)
    df["selected_rank"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    if df.empty or top_k <= 0:
        return df

    xs = df["x"].to_numpy(dtype=np.float64)
    ys = df["y"].to_numpy(dtype=np.float64)
    selected_idx: List[int] = []

    for i in range(len(df)):
        if len(selected_idx) >= top_k:
            break
        if selected_idx:
            sel_x = xs[selected_idx]
            sel_y = ys[selected_idx]
            if float(np.min(np.hypot(sel_x - xs[i], sel_y - ys[i]))) < min_spacing_m:
                continue
        selected_idx.append(i)
        df.loc[i, "selected_rank"] = len(selected_idx)

    return df


def score_station_expansions(
    stations: pd.DataFrame,
    floating: pd.DataFrame,
    edges: Optional[pd.DataFrame],
    stockout_probs: Optional[pd.DataFrame],
    downtime: Optional[pd.DataFrame],
    cfg: SitingConfig,
) -> pd.DataFrame:
    """Rank existing stations that need extra docks/bikes based on overflow + stockout risk."""

    out = stations[["station_id", "name", "lat", "lon", "capacity"]].copy().reset_index(drop=True)
    out["station_id"] = out["station_id"].astype(str)
    out["name"] = out["name"].fillna(out["station_id"]).astype(str)
    sx, sy = equirectangular_xy(out["lat"].to_numpy(), out["lon"].to_numpy())
    st_xy = np.column_stack([sx, sy])

    overflow_bikes = np.zeros(len(out), dtype=np.int32)
    if not floating.empty:
        fl_xy = np.column_stack([floating["x"].to_numpy(), floating["y"].to_numpy()])
        fl_tree = cKDTree(fl_xy)
        bike_codes = pd.Categorical(floating["bike_id"]).codes
        neighbors = fl_tree.query_ball_point(st_xy, r=cfg.overflow_radius_m)
        for i, idxs in enumerate(neighbors):
            if idxs:
                overflow_bikes[i] = int(np.unique(bike_codes[idxs]).size)

    peak_prob, down_frac = _station_stockout_metrics(out, stockout_probs, downtime)
    active_cap = out["capacity"].fillna(0).to_numpy(dtype=np.float64) > 0
    peak_prob = np.where(active_cap, peak_prob, 0.0)
    down_frac = np.where(active_cap, down_frac, 0.0)

    dep_map: dict[str, int] = {}
    if edges is not None and not edges.empty:
        dep_map = (
            edges.assign(origin_station_id=edges["origin_station_id"].astype(str))
            .groupby("origin_station_id")["trip_count"]
            .sum()
            .to_dict()
        )
    total_deps = np.asarray([int(dep_map.get(sid, 0)) for sid in out["station_id"]], dtype=np.int64)

    out["overflow_unique_bikes"] = overflow_bikes
    out["peak_stockout_prob"] = peak_prob
    out["downtime_fraction"] = down_frac
    out["total_departures"] = total_deps

    overflow_norm = _norm_log1p(overflow_bikes.astype(np.float64))
    dep_norm = _norm_log1p(total_deps.astype(np.float64))
    out["expansion_score"] = (
        0.45 * overflow_norm + 0.35 * peak_prob + 0.20 * dep_norm
    )
    return out.sort_values("expansion_score", ascending=False).reset_index(drop=True)


def score_station_candidates(
    stations: pd.DataFrame,
    floating: pd.DataFrame,
    edges: Optional[pd.DataFrame] = None,
    stockout_probs: Optional[pd.DataFrame] = None,
    downtime: Optional[pd.DataFrame] = None,
    config: Optional[SitingConfig] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Score candidate new stations and existing-station expansion priorities."""

    cfg = config or SitingConfig()
    st = stations.copy()
    st["station_id"] = st["station_id"].astype(str)
    st["name"] = st["name"].fillna(st["station_id"]).astype(str)

    candidates = _build_candidate_grid(st, floating, cfg)
    u_bikes, u_days, fl_score = _compute_floating_signal(candidates, floating, cfg.floating_radius_m)
    corr_flow, corr_score = _compute_corridor_signal(candidates, st, edges, cfg)
    so_pressure, so_score = _compute_stockout_signal(candidates, st, stockout_probs, downtime, cfg)

    candidates["floating_unique_bikes"] = u_bikes
    candidates["floating_unique_days"] = u_days
    candidates["floating_score"] = fl_score
    candidates["corridor_flow"] = corr_flow
    candidates["corridor_score"] = corr_score
    candidates["stockout_pressure"] = so_pressure
    candidates["stockout_score"] = so_score
    candidates["need_score"] = (
        cfg.weight_floating * fl_score
        + cfg.weight_corridor * corr_score
        + cfg.weight_stockout * so_score
    )

    keep_mask = (candidates["floating_unique_bikes"] >= cfg.min_unique_bikes) | (
        candidates["corridor_score"] >= cfg.min_corridor_score
    )
    filtered = candidates.loc[keep_mask].copy().reset_index(drop=True)
    ranked = select_top_candidates(filtered, top_k=cfg.top_k, min_spacing_m=cfg.min_candidate_spacing_m)

    expansions = score_station_expansions(st, floating, edges, stockout_probs, downtime, cfg)
    return ranked, expansions
