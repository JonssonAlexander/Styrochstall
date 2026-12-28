"""GBFS data ingestion with snapshot versioning and Parquet-store support."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
import requests

from styrstell.config import DataPaths, GBFSFeedConfig
from styrstell.utils import ensure_directory

VALID_TIERS = ("main", "secondary", "all")


@dataclass(frozen=True)
class SnapshotMetadata:
    """Metadata describing a stored GBFS snapshot."""

    timestamp: datetime
    directory: Path
    files: Dict[str, Path]


class GBFSLoader:
    """Loader that reads GBFS data from raw JSON snapshots or the compacted Parquet store."""

    def __init__(self, data_paths: DataPaths, config: GBFSFeedConfig) -> None:
        self._data_paths = data_paths
        self._config = config
        self._raw_root = data_paths.raw / "GBFS"
        self._parquet_root = data_paths.parquet

    def has_parquet_store(self) -> bool:
        """Return True if the compacted GBFS Parquet store is present."""

        return (
            (self._parquet_root / "gbfs_station_status").exists()
            and (self._parquet_root / "station_information.parquet").exists()
        )

    def _tier_files(self, subdir: str, tier: str = "main") -> List[Path]:
        if tier not in VALID_TIERS:
            raise ValueError(f"Unsupported tier {tier!r}; expected one of {VALID_TIERS}.")
        tiers = ["main", "secondary"] if tier == "all" else [tier]
        files: List[Path] = []
        for t in tiers:
            tier_dir = self._parquet_root / subdir / t
            if tier_dir.exists():
                files.extend(sorted(tier_dir.glob("*.parquet")))
        return files

    def list_snapshots(self) -> Iterable[SnapshotMetadata]:
        """Yield available raw JSON snapshots ordered by timestamp."""

        if not self._raw_root.exists():
            return
        for directory in sorted(self._raw_root.iterdir()):
            if not directory.is_dir():
                continue
            try:
                ts = datetime.fromisoformat(directory.name)
            except ValueError:
                continue
            files = {f.stem: f for f in directory.glob("*.json")}
            yield SnapshotMetadata(timestamp=ts, directory=directory, files=files)

    def latest_snapshot(self) -> Optional[SnapshotMetadata]:
        """Return the most recent raw JSON snapshot if one exists."""

        snapshots = list(self.list_snapshots())
        return snapshots[-1] if snapshots else None

    def fetch_snapshot(self, timestamp: Optional[datetime] = None) -> SnapshotMetadata:
        """Fetch GBFS feeds and persist them under a timestamped directory."""

        ts = timestamp or datetime.now(timezone.utc)
        label = ts.replace(microsecond=0).isoformat()
        raw_root = ensure_directory(self._raw_root)
        snapshot_dir = ensure_directory(raw_root / label)
        files: Dict[str, Path] = {}
        for feed_name, url in self._iter_feeds().items():
            response = self._request_with_retries(url)
            response.json()
            target = snapshot_dir / f"{feed_name}.json"
            target.write_text(response.text, encoding="utf-8")
            files[feed_name] = target
        return SnapshotMetadata(timestamp=ts, directory=snapshot_dir, files=files)

    def load_station_information(self, snapshot: Optional[SnapshotMetadata] = None) -> pd.DataFrame:
        """Load station metadata from a raw snapshot or fall back to station_information.parquet."""

        meta = snapshot or self.latest_snapshot()
        if meta is not None and "station_information" in meta.files:
            payload = self._read_json(meta.files["station_information"])
            data = payload.get("data", {}).get("stations", [])
            df = pd.json_normalize(data)
            expected = ["station_id", "name", "lat", "lon", "capacity"]
            for column in expected:
                if column not in df.columns:
                    df[column] = None
            capacity = self._coerce_numeric(df.get("capacity"), df.index)
            vehicle_capacity = self._coerce_numeric(df.get("vehicle_capacity"), df.index)
            docks = self._coerce_numeric(df.get("docks"), df.index)
            df["capacity"] = capacity.fillna(vehicle_capacity).fillna(docks).fillna(0)
            df["station_id"] = df["station_id"].astype(str)
            df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
            df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
            df["capacity"] = pd.to_numeric(df["capacity"], errors="coerce").fillna(0).astype(int)
            return df

        pq_path = self._parquet_root / "station_information.parquet"
        if pq_path.exists():
            df = pd.read_parquet(pq_path)
            if "last_seen_at" in df.columns:
                df = df.sort_values("last_seen_at").drop_duplicates("station_id", keep="last")
            df = df.copy()
            df["station_id"] = df["station_id"].astype(str)
            df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
            df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
            df["capacity"] = pd.to_numeric(df["capacity"], errors="coerce").fillna(0).astype(int)
            return df.reset_index(drop=True)

        raise FileNotFoundError("No station_information snapshot or Parquet file available.")

    def load_station_status(self, snapshot: Optional[SnapshotMetadata] = None) -> pd.DataFrame:
        """Load station status records from a raw snapshot."""

        meta = snapshot or self.latest_snapshot()
        if meta is None or "station_status" not in meta.files:
            raise FileNotFoundError("No station_status snapshot available.")
        payload = self._read_json(meta.files["station_status"])
        last_updated = payload.get("last_updated") or payload.get("ttl")
        timestamp = (
            datetime.fromtimestamp(last_updated, tz=timezone.utc) if last_updated else datetime.now(timezone.utc)
        )
        stations = payload.get("data", {}).get("stations", [])
        df = pd.json_normalize(stations)
        defaults = {
            "num_bikes_available": 0,
            "num_docks_available": 0,
            "is_installed": True,
            "is_renting": True,
            "is_returning": True,
        }
        for key, default in defaults.items():
            if key not in df.columns:
                df[key] = default
        df["station_id"] = df["station_id"].astype(str)
        df["last_reported"] = pd.to_datetime(df.get("last_reported"), unit="s", utc=True, errors="coerce")
        df["snapshot_ts"] = timestamp
        return df

    def load_station_status_panel(
        self,
        tier: str = "main",
        max_snapshot_gap_seconds: Optional[float] = None,
    ) -> pd.DataFrame:
        """Load station status rows from the compacted Parquet store."""

        files = self._tier_files("gbfs_station_status", tier=tier)
        if not files:
            raise FileNotFoundError(
                f"No gbfs_station_status Parquet files found for tier={tier!r} under {self._parquet_root}."
            )
        frames = [pd.read_parquet(p) for p in files]
        df = pd.concat(frames, ignore_index=True)
        df["snapshot_ts"] = pd.to_datetime(df["snapshot_ts"], utc=True)
        if "last_reported" in df.columns:
            df["last_reported"] = pd.to_datetime(df["last_reported"], utc=True, errors="coerce")
        df["station_id"] = df["station_id"].astype(str)
        if max_snapshot_gap_seconds is not None and "prev_snapshot_gap_seconds" in df.columns:
            mask = df["prev_snapshot_gap_seconds"].isna() | (
                df["prev_snapshot_gap_seconds"] <= float(max_snapshot_gap_seconds)
            )
            df = df.loc[mask].copy()
        return df.sort_values(["snapshot_ts", "station_id"]).reset_index(drop=True)

    def _iter_feeds(self) -> Dict[str, str]:
        feeds = dict(self._config.feeds)
        if not self._config.include_free_bike_status:
            feeds.pop("free_bike_status", None)
        return feeds

    def _request_with_retries(self, url: str) -> requests.Response:
        for attempt in range(self._config.max_retries + 1):
            response = requests.get(url, timeout=self._config.request_timeout)
            if response.ok:
                return response
            if attempt == self._config.max_retries:
                response.raise_for_status()
        raise RuntimeError("Unreachable code path in _request_with_retries")

    @staticmethod
    def _coerce_numeric(series: Optional[pd.Series], index: pd.Index) -> pd.Series:
        if series is None:
            return pd.Series(float("nan"), index=index, dtype="float64")
        return pd.to_numeric(series, errors="coerce")

    @staticmethod
    def _read_json(path: Path) -> Dict[str, object]:
        import json

        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
