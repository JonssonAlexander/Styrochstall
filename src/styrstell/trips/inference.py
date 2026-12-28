"""Vectorized trip timeline construction and inference."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class TripInferenceConfig:
    """Parameters controlling trip inference heuristics."""

    min_duration_seconds: float = 60.0
    max_duration_seconds: float = 3 * 3600.0
    min_distance_km: float = 0.00
    max_speed_kmph: float = 35.0
    ignore_nighttime: bool = True
    nighttime_start_hour: int = 1
    nighttime_end_hour: int = 5
    nighttime_max_duration_seconds: float = 90 * 60.0
    max_snapshot_gap_seconds: Optional[float] = None


def build_bike_timelines(snapshots: Iterable[Tuple[datetime, pd.DataFrame]]) -> pd.DataFrame:
    """Stack snapshot observations into a bike timeline dataframe."""

    frames: List[pd.DataFrame] = []
    for timestamp, frame in snapshots:
        if frame.empty:
            continue
        local = frame.copy()
        ts = pd.to_datetime(timestamp, utc=True)
        local["timestamp"] = ts
        frames.append(local)
    if not frames:
        return pd.DataFrame(columns=["timestamp", "bike_id", "station_id", "lat", "lon"])
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.loc[combined["station_id"].notna()].copy()
    combined["timestamp"] = pd.to_datetime(combined["timestamp"], utc=True)
    combined["bike_id"] = combined["bike_id"].astype(str)
    combined["station_id"] = combined["station_id"].astype(str)
    combined["lat"] = pd.to_numeric(combined.get("lat"), errors="coerce")
    combined["lon"] = pd.to_numeric(combined.get("lon"), errors="coerce")
    combined = combined.sort_values(["bike_id", "timestamp"]).reset_index(drop=True)
    return combined


def infer_trips_from_timelines(
    timelines: pd.DataFrame,
    config: TripInferenceConfig | None = None,
    snapshot_timestamps: Optional[Iterable[datetime]] = None,
) -> pd.DataFrame:
    """Infer trips from bike timelines using vectorized shift operations.

    Parameters
    ----------
    timelines:
        Observations with columns ``timestamp``, ``bike_id``, ``station_id``, ``lat``, ``lon``.
    config:
        Heuristic thresholds (including optional ``max_snapshot_gap_seconds``).
    snapshot_timestamps:
        Optional collection of all system snapshot UTC timestamps. When provided, computes
        ``snapshot_gap_count`` (feed intervals spanned) and ``feed_max_gap_seconds`` (largest
        gap between consecutive system snapshots overlapping the trip window) and applies
        ``config.max_snapshot_gap_seconds`` to ``feed_max_gap_seconds`` as well.
    """

    if timelines.empty or len(timelines) < 2:
        return pd.DataFrame(columns=_trip_columns())
    cfg = config or TripInferenceConfig()

    df = timelines[["bike_id", "timestamp", "station_id", "lat", "lon"]].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["bike_id"] = df["bike_id"].astype(str)
    df["station_id"] = df["station_id"].astype(str)
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values(["bike_id", "timestamp"], kind="mergesort").reset_index(drop=True)

    if len(df) < 2:
        return pd.DataFrame(columns=_trip_columns())

    prev_bike = df["bike_id"].shift(1)
    prev_station = df["station_id"].shift(1)
    prev_ts = df["timestamp"].shift(1)
    prev_lat = df["lat"].shift(1)
    prev_lon = df["lon"].shift(1)

    is_transition = (df["bike_id"] == prev_bike) & (df["station_id"] != prev_station)
    if not bool(is_transition.any()):
        return pd.DataFrame(columns=_trip_columns())

    cand = pd.DataFrame(
        {
            "bike_id": df.loc[is_transition, "bike_id"].to_numpy(),
            "origin_station_id": prev_station.loc[is_transition].to_numpy(),
            "destination_station_id": df.loc[is_transition, "station_id"].to_numpy(),
            "origin_last_seen_at": prev_ts.loc[is_transition].to_numpy(),
            "destination_first_seen_at": df.loc[is_transition, "timestamp"].to_numpy(),
            "origin_lat": prev_lat.loc[is_transition].to_numpy(dtype=np.float64),
            "origin_lon": prev_lon.loc[is_transition].to_numpy(dtype=np.float64),
            "destination_lat": df.loc[is_transition, "lat"].to_numpy(dtype=np.float64),
            "destination_lon": df.loc[is_transition, "lon"].to_numpy(dtype=np.float64),
        }
    )
    cand["origin_last_seen_at"] = pd.to_datetime(cand["origin_last_seen_at"], utc=True)
    cand["destination_first_seen_at"] = pd.to_datetime(cand["destination_first_seen_at"], utc=True)

    gap_seconds = (cand["destination_first_seen_at"] - cand["origin_last_seen_at"]).dt.total_seconds().to_numpy(dtype=np.float64)
    mask = (gap_seconds > 0) & (gap_seconds >= cfg.min_duration_seconds) & (gap_seconds <= cfg.max_duration_seconds)

    if cfg.max_snapshot_gap_seconds is not None:
        mask &= gap_seconds <= float(cfg.max_snapshot_gap_seconds)

    if cfg.ignore_nighttime:
        hours = cand["origin_last_seen_at"].dt.hour.to_numpy()
        if cfg.nighttime_start_hour <= cfg.nighttime_end_hour:
            in_night = (hours >= cfg.nighttime_start_hour) & (hours < cfg.nighttime_end_hour)
        else:
            in_night = (hours >= cfg.nighttime_start_hour) | (hours < cfg.nighttime_end_hour)
        mask &= ~(in_night & (gap_seconds > cfg.nighttime_max_duration_seconds))

    if not bool(mask.any()):
        return pd.DataFrame(columns=_trip_columns())

    cand = cand.loc[mask].copy().reset_index(drop=True)
    gap_seconds = gap_seconds[mask]

    distance_km = _haversine_km_vec(
        cand["origin_lat"].to_numpy(dtype=np.float64),
        cand["origin_lon"].to_numpy(dtype=np.float64),
        cand["destination_lat"].to_numpy(dtype=np.float64),
        cand["destination_lon"].to_numpy(dtype=np.float64),
    )
    has_dist = ~np.isnan(distance_km)
    speed_kmph = np.where(has_dist, (distance_km / gap_seconds) * 3600.0, np.nan)

    dist_mask = (~has_dist) | (distance_km >= cfg.min_distance_km)
    speed_mask = (~has_dist) | (speed_kmph <= cfg.max_speed_kmph)
    phys_mask = dist_mask & speed_mask

    if not bool(phys_mask.any()):
        return pd.DataFrame(columns=_trip_columns())

    cand = cand.loc[phys_mask].copy().reset_index(drop=True)
    gap_seconds = gap_seconds[phys_mask]
    distance_km = distance_km[phys_mask]
    speed_kmph = speed_kmph[phys_mask]

    if snapshot_timestamps is not None:
        gap_counts, feed_max_gaps = _compute_feed_gap_metrics(
            cand["origin_last_seen_at"],
            cand["destination_first_seen_at"],
            snapshot_timestamps,
        )
        if cfg.max_snapshot_gap_seconds is not None:
            feed_mask = np.isnan(feed_max_gaps) | (feed_max_gaps <= float(cfg.max_snapshot_gap_seconds))
            if not bool(feed_mask.any()):
                return pd.DataFrame(columns=_trip_columns())
            cand = cand.loc[feed_mask].copy().reset_index(drop=True)
            gap_seconds = gap_seconds[feed_mask]
            distance_km = distance_km[feed_mask]
            speed_kmph = speed_kmph[feed_mask]
            gap_counts = gap_counts[feed_mask]
            feed_max_gaps = feed_max_gaps[feed_mask]
    else:
        gap_counts = np.ones(len(cand), dtype=np.int32)
        feed_max_gaps = gap_seconds.copy()

    midpoint = cand["origin_last_seen_at"] + (cand["destination_first_seen_at"] - cand["origin_last_seen_at"]) / 2
    cand["estimated_departure_time"] = midpoint
    cand["estimated_arrival_time"] = midpoint
    cand["duration_seconds"] = gap_seconds
    cand["distance_km"] = distance_km
    cand["average_speed_kmph"] = speed_kmph
    cand["snapshot_gap_seconds"] = gap_seconds
    cand["snapshot_gap_count"] = gap_counts
    cand["feed_max_gap_seconds"] = feed_max_gaps

    return cand[_trip_columns()].sort_values(["bike_id", "estimated_departure_time"]).reset_index(drop=True)


def _compute_feed_gap_metrics(
    start_series: pd.Series,
    end_series: pd.Series,
    snapshot_timestamps: Iterable[datetime],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (snapshot_gap_count, feed_max_gap_seconds) using a sparse table RMQ."""

    snap_idx = pd.to_datetime(list(snapshot_timestamps), utc=True)
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    snap_sec = np.unique(((snap_idx - epoch).total_seconds()).to_numpy(dtype=np.float64))
    n = len(snap_sec)
    m = len(start_series)
    if n < 2 or m == 0:
        return np.ones(m, dtype=np.int32), np.full(m, np.nan, dtype=np.float64)

    feed_gaps = np.diff(snap_sec)  # length n - 1; feed_gaps[j] = snap[j+1] - snap[j]
    start_sec = (start_series - epoch).dt.total_seconds().to_numpy(dtype=np.float64)
    end_sec = (end_series - epoch).dt.total_seconds().to_numpy(dtype=np.float64)

    i_start = np.clip(np.searchsorted(snap_sec, start_sec, side="right") - 1, 0, n - 2)
    i_end = np.clip(np.searchsorted(snap_sec, end_sec, side="left"), 1, n - 1)
    right = np.maximum(i_start + 1, i_end)
    gap_counts = (right - i_start).astype(np.int32)

    # Sparse table over feed_gaps for O(1) vectorized range-maximum queries
    g_len = len(feed_gaps)
    max_k = int(np.floor(np.log2(g_len))) + 1
    st = np.empty((max_k, g_len), dtype=np.float64)
    st[0] = feed_gaps
    for k in range(1, max_k):
        span = 1 << (k - 1)
        st[k, : g_len - (1 << k) + 1] = np.maximum(
            st[k - 1, : g_len - (1 << k) + 1],
            st[k - 1, span : g_len - span + 1],
        )
        if (1 << k) - 1 > 0:
            st[k, g_len - (1 << k) + 1 :] = 0.0

    # Interval indices in feed_gaps are [i_start, right - 1]
    l_idx = i_start
    r_idx = right - 1
    length = r_idx - l_idx + 1
    k_q = np.floor(np.log2(length)).astype(np.int32)
    max_gaps = np.maximum(
        st[k_q, l_idx],
        st[k_q, r_idx - (1 << k_q) + 1],
    )
    return gap_counts, max_gaps


def _trip_columns() -> List[str]:
    return [
        "bike_id",
        "origin_station_id",
        "destination_station_id",
        "origin_last_seen_at",
        "destination_first_seen_at",
        "estimated_departure_time",
        "estimated_arrival_time",
        "duration_seconds",
        "distance_km",
        "average_speed_kmph",
        "snapshot_gap_seconds",
        "snapshot_gap_count",
        "feed_max_gap_seconds",
        "origin_lat",
        "origin_lon",
        "destination_lat",
        "destination_lon",
    ]


def _haversine_km_vec(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    c = 2.0 * np.arcsin(np.sqrt(a))
    return 6371.0 * c
