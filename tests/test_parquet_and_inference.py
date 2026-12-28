"""Tests for Parquet-backed loaders and vectorized trip inference with max-gap filtering."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from styrstell.config import DataPaths, GBFSFeedConfig
from styrstell.loaders import GBFSLoader
from styrstell.trips import (
    TripInferenceConfig,
    infer_trips_from_timelines,
    load_free_bike_timeline,
    load_maps_bike_timeline,
    load_snapshot_index,
)


def _write_parquet_fixture(root: Path) -> DataPaths:
    paths = DataPaths(root=root)
    pq = paths.parquet
    (pq / "gbfs_station_status" / "main").mkdir(parents=True, exist_ok=True)
    (pq / "gbfs_station_status" / "secondary").mkdir(parents=True, exist_ok=True)
    (pq / "gbfs_free_bikes" / "main").mkdir(parents=True, exist_ok=True)
    (pq / "gbfs_free_bikes" / "secondary").mkdir(parents=True, exist_ok=True)
    (pq / "maps_bikes" / "main").mkdir(parents=True, exist_ok=True)
    (pq / "maps_bikes" / "secondary").mkdir(parents=True, exist_ok=True)

    t0 = datetime(2025, 10, 2, 10, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(minutes=15)
    t2 = datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc)
    t3 = t2 + timedelta(minutes=20)
    t4 = t3 + timedelta(hours=2)

    pd.DataFrame(
        [
            {
                "station_id": "A",
                "name": "Alpha",
                "lat": 57.70,
                "lon": 11.97,
                "capacity": 10,
                "first_seen_at": t0,
                "last_seen_at": t1,
            },
            {
                "station_id": "A",
                "name": "Alpha Renamed",
                "lat": 57.70,
                "lon": 11.97,
                "capacity": 12,
                "first_seen_at": t2,
                "last_seen_at": t4,
            },
            {
                "station_id": "B",
                "name": "Beta",
                "lat": 57.71,
                "lon": 11.98,
                "capacity": 8,
                "first_seen_at": t0,
                "last_seen_at": t4,
            },
        ]
    ).to_parquet(pq / "station_information.parquet", index=False)

    pd.DataFrame(
        [
            {"source": "gbfs", "tier": "main", "month": "2025-10", "timestamp": t0, "prev_snapshot_gap_seconds": float("nan"), "next_snapshot_gap_seconds": 900.0, "record_count": 2},
            {"source": "gbfs", "tier": "main", "month": "2025-10", "timestamp": t1, "prev_snapshot_gap_seconds": 900.0, "next_snapshot_gap_seconds": float("nan"), "record_count": 2},
            {"source": "gbfs", "tier": "secondary", "month": "2026-03", "timestamp": t2, "prev_snapshot_gap_seconds": 900.0, "next_snapshot_gap_seconds": 1200.0, "record_count": 1},
            {"source": "gbfs", "tier": "secondary", "month": "2026-03", "timestamp": t3, "prev_snapshot_gap_seconds": 1200.0, "next_snapshot_gap_seconds": 7200.0, "record_count": 1},
            {"source": "gbfs", "tier": "secondary", "month": "2026-03", "timestamp": t4, "prev_snapshot_gap_seconds": 7200.0, "next_snapshot_gap_seconds": float("nan"), "record_count": 1},
            {"source": "maps", "tier": "main", "month": "2025-10", "timestamp": t0, "prev_snapshot_gap_seconds": float("nan"), "next_snapshot_gap_seconds": 900.0, "record_count": 2},
            {"source": "maps", "tier": "main", "month": "2025-10", "timestamp": t1, "prev_snapshot_gap_seconds": 900.0, "next_snapshot_gap_seconds": float("nan"), "record_count": 2},
            {"source": "maps", "tier": "secondary", "month": "2026-03", "timestamp": t2, "prev_snapshot_gap_seconds": 900.0, "next_snapshot_gap_seconds": 1200.0, "record_count": 1},
            {"source": "maps", "tier": "secondary", "month": "2026-03", "timestamp": t3, "prev_snapshot_gap_seconds": 1200.0, "next_snapshot_gap_seconds": 7200.0, "record_count": 1},
            {"source": "maps", "tier": "secondary", "month": "2026-03", "timestamp": t4, "prev_snapshot_gap_seconds": 7200.0, "next_snapshot_gap_seconds": float("nan"), "record_count": 1},
        ]
    ).to_parquet(pq / "snapshots_index.parquet", index=False)

    pd.DataFrame(
        [
            {"snapshot_ts": t0, "station_id": "A", "num_bikes_available": 5, "num_docks_available": 5, "is_installed": True, "is_renting": True, "is_returning": True, "last_reported": t0, "prev_snapshot_gap_seconds": float("nan")},
            {"snapshot_ts": t1, "station_id": "A", "num_bikes_available": 4, "num_docks_available": 6, "is_installed": True, "is_renting": True, "is_returning": True, "last_reported": t1, "prev_snapshot_gap_seconds": 900.0},
        ]
    ).to_parquet(pq / "gbfs_station_status" / "main" / "2025-10.parquet", index=False)

    pd.DataFrame(
        [
            {"snapshot_ts": t2, "station_id": "A", "num_bikes_available": 3, "num_docks_available": 9, "is_installed": True, "is_renting": True, "is_returning": True, "last_reported": t2, "prev_snapshot_gap_seconds": 900.0},
            {"snapshot_ts": t4, "station_id": "A", "num_bikes_available": 2, "num_docks_available": 10, "is_installed": True, "is_renting": True, "is_returning": True, "last_reported": t4, "prev_snapshot_gap_seconds": 7200.0},
        ]
    ).to_parquet(pq / "gbfs_station_status" / "secondary" / "2026-03.parquet", index=False)

    pd.DataFrame(
        [
            {"snapshot_ts": t0, "bike_id": "b1", "station_id": "A", "lat": 57.70, "lon": 11.97, "vehicle_type_id": "15", "is_reserved": False, "is_disabled": False},
            {"snapshot_ts": t0, "bike_id": "b2", "station_id": None, "lat": 57.705, "lon": 11.975, "vehicle_type_id": "15", "is_reserved": False, "is_disabled": False},
            {"snapshot_ts": t1, "bike_id": "b1", "station_id": "B", "lat": 57.71, "lon": 11.98, "vehicle_type_id": "15", "is_reserved": False, "is_disabled": False},
        ]
    ).to_parquet(pq / "gbfs_free_bikes" / "main" / "2025-10.parquet", index=False)

    pd.DataFrame(
        [
            {"snapshot_ts": t0, "bike_id": "101", "station_id": "A", "lat": 57.70, "lon": 11.97, "vehicle_type_id": "15", "state": "ok"},
            {"snapshot_ts": t0, "bike_id": "102", "station_id": "A", "lat": 57.70, "lon": 11.97, "vehicle_type_id": "15", "state": "reserved"},
            {"snapshot_ts": t1, "bike_id": "101", "station_id": "B", "lat": 57.71, "lon": 11.98, "vehicle_type_id": "15", "state": "ok"},
        ]
    ).to_parquet(pq / "maps_bikes" / "main" / "2025-10.parquet", index=False)

    pd.DataFrame(
        [
            {"snapshot_ts": t2, "bike_id": "101", "station_id": "A", "lat": 57.70, "lon": 11.97, "vehicle_type_id": "15", "state": "ok"},
            {"snapshot_ts": t3, "bike_id": "101", "station_id": "B", "lat": 57.71, "lon": 11.98, "vehicle_type_id": "15", "state": "ok"},
            {"snapshot_ts": t4, "bike_id": "101", "station_id": "A", "lat": 57.70, "lon": 11.97, "vehicle_type_id": "15", "state": "ok"},
        ]
    ).to_parquet(pq / "maps_bikes" / "secondary" / "2026-03.parquet", index=False)

    return paths


def test_gbfs_loader_parquet_store(tmp_path: Path) -> None:
    paths = _write_parquet_fixture(tmp_path / "data")
    loader = GBFSLoader(paths, GBFSFeedConfig())
    assert loader.has_parquet_store()
    assert not (paths.raw / "GBFS").exists()

    info = loader.load_station_information()
    assert len(info) == 2
    assert info.loc[info["station_id"] == "A", "name"].iloc[0] == "Alpha Renamed"

    main_panel = loader.load_station_status_panel(tier="main")
    assert len(main_panel) == 2

    sec_unfiltered = loader.load_station_status_panel(tier="secondary")
    assert len(sec_unfiltered) == 2

    sec_filtered = loader.load_station_status_panel(tier="secondary", max_snapshot_gap_seconds=3600)
    assert len(sec_filtered) == 1


def test_timeline_loaders_and_gap_filtering(tmp_path: Path) -> None:
    paths = _write_parquet_fixture(tmp_path / "data")

    free_tl = load_free_bike_timeline(paths, tier="main")
    assert len(free_tl) == 2  # null station_id filtered out

    maps_main = load_maps_bike_timeline(paths, tier="main")
    assert len(maps_main) == 2  # reserved bike filtered out

    maps_sec = load_maps_bike_timeline(paths, tier="secondary")
    idx_sec = load_snapshot_index(paths, source="maps", tier="secondary")

    cfg_all = TripInferenceConfig(min_duration_seconds=60, max_duration_seconds=10800, max_speed_kmph=35, ignore_nighttime=False)
    trips_all = infer_trips_from_timelines(maps_sec, cfg_all, snapshot_timestamps=idx_sec["timestamp"])
    assert len(trips_all) == 2

    cfg_gap = TripInferenceConfig(
        min_duration_seconds=60,
        max_duration_seconds=10800,
        max_speed_kmph=35,
        ignore_nighttime=False,
        max_snapshot_gap_seconds=3600,
    )
    trips_gap = infer_trips_from_timelines(maps_sec, cfg_gap, snapshot_timestamps=idx_sec["timestamp"])
    assert len(trips_gap) == 1
    assert trips_gap.iloc[0]["duration_seconds"] == 1200.0
    assert trips_gap.iloc[0]["feed_max_gap_seconds"] == 1200.0


def test_feed_max_gap_catches_hidden_system_outage() -> None:
    t0 = datetime(2026, 4, 1, 10, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(minutes=10)
    t2 = t1 + timedelta(minutes=90)  # big feed outage in the middle
    t3 = t2 + timedelta(minutes=10)

    timelines = pd.DataFrame(
        [
            {"bike_id": "b1", "timestamp": t0, "station_id": "A", "lat": 57.70, "lon": 11.97},
            {"bike_id": "b1", "timestamp": t3, "station_id": "B", "lat": 57.71, "lon": 11.98},
        ]
    )
    # Transition duration is 110 min <= 120 min, so observation-gap check alone allows it,
    # while feed_max_gap_seconds = 90 min (5400s) blocks it when max_snapshot_gap_seconds = 3600.
    cfg = TripInferenceConfig(
        min_duration_seconds=60,
        max_duration_seconds=7200,
        max_speed_kmph=35,
        ignore_nighttime=False,
        max_snapshot_gap_seconds=3600,
    )
    trips = infer_trips_from_timelines(timelines, cfg, snapshot_timestamps=[t0, t1, t2, t3])
    assert trips.empty

    cfg_loose = TripInferenceConfig(
        min_duration_seconds=60,
        max_duration_seconds=7200,
        max_speed_kmph=35,
        ignore_nighttime=False,
        max_snapshot_gap_seconds=7200,
    )
    trips_loose = infer_trips_from_timelines(timelines, cfg_loose, snapshot_timestamps=[t0, t1, t2, t3])
    assert len(trips_loose) == 1
    assert trips_loose.iloc[0]["snapshot_gap_count"] == 3
    assert trips_loose.iloc[0]["feed_max_gap_seconds"] == 5400.0
