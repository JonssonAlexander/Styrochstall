"""Snapshot iterators and Parquet-backed timeline loaders for GBFS and MAPS."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Tuple

import pandas as pd

from styrstell.config import DataPaths

FREE_BIKE_FILENAME = "free_bike_status.json"
MAPS_FILENAME = "nextbike_live.json"
VALID_TIERS = ("main", "secondary", "all")


def _tier_parquet_files(data_paths: DataPaths, subdir: str, tier: str = "main") -> List[Path]:
    if tier not in VALID_TIERS:
        raise ValueError(f"Unsupported tier {tier!r}; expected one of {VALID_TIERS}.")
    tiers = ["main", "secondary"] if tier == "all" else [tier]
    files: List[Path] = []
    for t in tiers:
        tier_dir = Path(data_paths.parquet) / subdir / t
        if tier_dir.exists():
            files.extend(sorted(tier_dir.glob("*.parquet")))
    return files


def has_parquet_bikes(data_paths: DataPaths, source: str, tier: str = "main") -> bool:
    """Return True if compacted Parquet bike files exist for the given source and tier."""

    src = source.lower()
    if src == "gbfs":
        subdir = "gbfs_free_bikes"
    elif src == "maps":
        subdir = "maps_bikes"
    else:
        raise ValueError(f"Unsupported source {source!r}; expected 'gbfs' or 'maps'.")
    return bool(_tier_parquet_files(data_paths, subdir, tier=tier))


def load_snapshot_index(
    data_paths: DataPaths,
    source: str,
    tier: str = "main",
) -> pd.DataFrame:
    """Load the snapshot cadence index for a source ('gbfs' or 'maps') and tier."""

    if tier not in VALID_TIERS:
        raise ValueError(f"Unsupported tier {tier!r}; expected one of {VALID_TIERS}.")
    index_path = Path(data_paths.parquet) / "snapshots_index.parquet"
    if not index_path.exists():
        raise FileNotFoundError(f"Snapshot index not found: {index_path}")
    df = pd.read_parquet(index_path)
    src = source.lower()
    df = df.loc[df["source"].str.lower() == src].copy()
    if tier != "all":
        df = df.loc[df["tier"] == tier].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def _filter_by_snapshot_gap(
    df: pd.DataFrame,
    data_paths: DataPaths,
    source: str,
    tier: str,
    max_snapshot_gap_seconds: float,
) -> pd.DataFrame:
    """Keep snapshots that participate in at least one interval <= max_snapshot_gap_seconds."""

    idx = load_snapshot_index(data_paths, source=source, tier=tier)
    max_gap = float(max_snapshot_gap_seconds)
    prev_ok = idx["prev_snapshot_gap_seconds"] <= max_gap
    next_ok = idx["next_snapshot_gap_seconds"] <= max_gap
    keep_ts = idx.loc[prev_ok.fillna(False) | next_ok.fillna(False), "timestamp"]
    return df.loc[df["snapshot_ts"].isin(keep_ts)].copy()


def load_free_bike_timeline(
    data_paths: DataPaths,
    tier: str = "main",
    max_snapshot_gap_seconds: Optional[float] = None,
) -> pd.DataFrame:
    """Load compacted GBFS free bike observations as a sorted bike timeline dataframe."""

    files = _tier_parquet_files(data_paths, "gbfs_free_bikes", tier=tier)
    if not files:
        raise FileNotFoundError(
            f"No gbfs_free_bikes Parquet files found for tier={tier!r} under {data_paths.parquet}."
        )
    frames = [pd.read_parquet(p) for p in files]
    df = pd.concat(frames, ignore_index=True)
    df["snapshot_ts"] = pd.to_datetime(df["snapshot_ts"], utc=True)
    if max_snapshot_gap_seconds is not None:
        df = _filter_by_snapshot_gap(
            df, data_paths, source="gbfs", tier=tier, max_snapshot_gap_seconds=max_snapshot_gap_seconds
        )
    mask = (~df["is_reserved"].fillna(False).astype(bool)) & (~df["is_disabled"].fillna(False).astype(bool)) & df["station_id"].notna()
    df = df.loc[mask].copy()
    df["timestamp"] = df["snapshot_ts"]
    df["bike_id"] = df["bike_id"].astype(str)
    df["station_id"] = df["station_id"].astype(str)
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    return df.sort_values(["bike_id", "timestamp"]).reset_index(drop=True)


def load_maps_bike_timeline(
    data_paths: DataPaths,
    tier: str = "main",
    max_snapshot_gap_seconds: Optional[float] = None,
) -> pd.DataFrame:
    """Load compacted MAPS bike observations as a sorted bike timeline dataframe."""

    files = _tier_parquet_files(data_paths, "maps_bikes", tier=tier)
    if not files:
        raise FileNotFoundError(
            f"No maps_bikes Parquet files found for tier={tier!r} under {data_paths.parquet}."
        )
    frames = [pd.read_parquet(p) for p in files]
    df = pd.concat(frames, ignore_index=True)
    df["snapshot_ts"] = pd.to_datetime(df["snapshot_ts"], utc=True)
    if max_snapshot_gap_seconds is not None:
        df = _filter_by_snapshot_gap(
            df, data_paths, source="maps", tier=tier, max_snapshot_gap_seconds=max_snapshot_gap_seconds
        )
    state_lower = df["state"].fillna("free").astype(str).str.lower()
    df = df.loc[~state_lower.isin({"disabled", "reserved"})].copy()
    df["timestamp"] = df["snapshot_ts"]
    df["bike_id"] = df["bike_id"].astype(str)
    df["station_id"] = df["station_id"].astype(str)
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    return df.sort_values(["bike_id", "timestamp"]).reset_index(drop=True)


def iter_free_bike_snapshots(
    data_paths: DataPaths,
    tier: str = "main",
) -> Iterator[Tuple[datetime, pd.DataFrame]]:
    """Yield timestamped bike observations from raw GBFS snapshots, or Parquet fallback."""

    snapshot_root = Path(data_paths.raw) / "GBFS"
    if snapshot_root.exists():
        dirs = list(sorted(_snapshot_directories(snapshot_root)))
        if dirs:
            for folder in dirs:
                timestamp = _parse_snapshot_timestamp(folder.name)
                file_path = folder / FREE_BIKE_FILENAME
                if not file_path.exists():
                    continue
                df = _load_free_bike_status(file_path)
                if df.empty:
                    continue
                yield timestamp, df
            return

    if has_parquet_bikes(data_paths, "gbfs", tier=tier):
        timeline = load_free_bike_timeline(data_paths, tier=tier)
        for ts, group in timeline.groupby("timestamp", sort=True):
            yield ts.to_pydatetime(), group.drop(columns=["timestamp"]).reset_index(drop=True)


def iter_maps_bike_snapshots(
    data_paths: DataPaths,
    tier: str = "main",
) -> Iterator[Tuple[datetime, pd.DataFrame]]:
    """Yield timestamped bike observations from raw Nextbike maps API snapshots, or Parquet fallback."""

    snapshot_root = Path(data_paths.raw) / "MAPS"
    if snapshot_root.exists():
        dirs = list(sorted(_snapshot_directories(snapshot_root)))
        if dirs:
            for folder in dirs:
                timestamp = _parse_snapshot_timestamp(folder.name)
                file_path = folder / MAPS_FILENAME
                if not file_path.exists():
                    continue
                df = _load_maps_snapshot(file_path)
                if df.empty:
                    continue
                yield timestamp, df
            return

    if has_parquet_bikes(data_paths, "maps", tier=tier):
        timeline = load_maps_bike_timeline(data_paths, tier=tier)
        for ts, group in timeline.groupby("timestamp", sort=True):
            yield ts.to_pydatetime(), group.drop(columns=["timestamp"]).reset_index(drop=True)


def _snapshot_directories(root: Path) -> Iterable[Path]:
    for child in root.iterdir():
        if child.is_dir():
            yield child


def _parse_snapshot_timestamp(label: str) -> datetime:
    try:
        ts = datetime.fromisoformat(label)
    except ValueError:
        ts = datetime.fromisoformat(label.replace("Z", "+00:00")) if label.endswith("Z") else datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _load_free_bike_status(path: Path) -> pd.DataFrame:
    import json

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    bikes = payload.get("data", {}).get("bikes", [])
    df = pd.json_normalize(bikes)
    if df.empty:
        return df
    columns = [
        "bike_id",
        "station_id",
        "lat",
        "lon",
        "vehicle_type_id",
        "is_reserved",
        "is_disabled",
    ]
    for col in columns:
        if col not in df.columns:
            df[col] = None
    df = df.loc[df["station_id"].notna()].copy()
    if df.empty:
        return df
    df = df.assign(
        bike_id=df["bike_id"].astype(str),
        station_id=df["station_id"].astype(str),
        lat=pd.to_numeric(df["lat"], errors="coerce"),
        lon=pd.to_numeric(df["lon"], errors="coerce"),
        is_reserved=df["is_reserved"].fillna(False).astype(bool),
        is_disabled=df["is_disabled"].fillna(False).astype(bool),
    )
    df = df.loc[(~df["is_reserved"]) & (~df["is_disabled"]), :]
    return df.reset_index(drop=True)


def _load_maps_snapshot(path: Path) -> pd.DataFrame:
    import json

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    records: List[dict] = []
    for country in payload.get("countries", []):
        for city in country.get("cities", []):
            for place in city.get("places", []):
                station_uid = place.get("uid") or place.get("id")
                if station_uid is None:
                    continue
                station_id = str(station_uid)
                lat = place.get("lat")
                lon = place.get("lng")
                bike_list = place.get("bike_list") or []
                bike_numbers = place.get("bike_numbers")

                extracted: List[dict] = []
                for bike in bike_list:
                    number = bike.get("number") or bike.get("num") or bike.get("bike_number")
                    if number is None:
                        continue
                    state = str(bike.get("state") or "free").lower()
                    extracted.append(
                        {
                            "number": number,
                            "state": state,
                            "bike_type": bike.get("bike_type"),
                        }
                    )

                if not extracted and bike_numbers:
                    if isinstance(bike_numbers, str):
                        numbers = [item.strip() for item in bike_numbers.split(",") if item.strip()]
                    elif isinstance(bike_numbers, list):
                        numbers = [str(item) for item in bike_numbers if item]
                    else:
                        numbers = []
                    extracted.extend(
                        {
                            "number": number,
                            "state": "free",
                            "bike_type": place.get("bike_types") or None,
                        }
                        for number in numbers
                    )

                for bike in extracted:
                    state = bike.get("state", "free").lower()
                    if state in {"disabled", "reserved"}:
                        continue
                    number = bike.get("number")
                    if number is None:
                        continue
                    records.append(
                        {
                            "bike_id": str(number),
                            "station_id": station_id,
                            "lat": lat,
                            "lon": lon,
                            "vehicle_type_id": bike.get("bike_type"),
                            "state": state,
                        }
                    )
    if not records:
        return pd.DataFrame(columns=["bike_id", "station_id", "lat", "lon", "vehicle_type_id", "state"])
    df = pd.DataFrame.from_records(records)
    df["lat"] = pd.to_numeric(df.get("lat"), errors="coerce")
    df["lon"] = pd.to_numeric(df.get("lon"), errors="coerce")
    return df
