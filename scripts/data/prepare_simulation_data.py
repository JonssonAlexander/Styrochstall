"""Prepare demand and inventory inputs for the Monte Carlo simulator."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import typer

from styrstell.utils import ensure_directory

app = typer.Typer(add_completion=False)
CANONICAL_DAY = pd.Timestamp("2025-10-01", tz="UTC")


def _load_parquet_station_inventory(parquet_dir: Path, tier: str = "main") -> Optional[pd.DataFrame]:
    status_dir = parquet_dir / "gbfs_station_status" / tier
    if not status_dir.exists():
        return None
    files = sorted(status_dir.glob("*.parquet"))
    if not files:
        return None
    frames = [
        pd.read_parquet(f, columns=["snapshot_ts", "station_id", "num_bikes_available"])
        for f in files
    ]
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"snapshot_ts": "timestamp", "num_bikes_available": "count"})
    df["source"] = "GBFS"
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["station_id"] = df["station_id"].astype(str)
    return df


@app.command()
def run(
    trips_path: Path = typer.Option(
        Path("data/processed/maps_trips.parquet"),
        "--trips",
        help="MAPS inferred trips parquet.",
    ),
    station_counts_path: Optional[Path] = typer.Option(
        None,
        "--station-counts",
        help="Optional parquet with time series of station bike counts (defaults to Parquet store if present).",
    ),
    parquet_dir: Path = typer.Option(
        Path("data/parquet"),
        "--parquet-dir",
        help="Path to compacted Parquet store for initial inventory.",
    ),
    tier: str = typer.Option(
        "main",
        "--tier",
        help="Parquet tier to use for initial inventory ('main' or 'secondary').",
    ),
    rebalancing_events_path: Path = typer.Option(
        Path("data/processed/rebalancing_events.parquet"),
        "--rebalance-events",
        help="Parquet with rebalancing dropoff/pickup events (optional if missing).",
    ),
    station_info_path: Path = typer.Option(
        Path("data/processed/station_information.parquet"),
        "--station-info",
        help="Station metadata used for station capacities.",
    ),
    time_granularity: str = typer.Option(
        "1h",
        "--time-granularity",
        help="Time binning offset matching the Markov chain (e.g. 15min, 1h).",
    ),
    snapshot_source: str = typer.Option(
        "GBFS",
        "--snapshot-source",
        help="Which source to use for initial inventory snapshot (GBFS, MAPS, or BOTH).",
    ),
    inventory_strategy: str = typer.Option(
        "median",
        "--inventory-strategy",
        help="How to derive initial bikes per station: first, last, mean, or median.",
    ),
    cyclic_day: bool = typer.Option(
        True,
        "--cyclic-day/--no-cyclic-day",
        help="Aggregate mean hourly departures across all days onto the canonical 24-hour UTC reference day.",
    ),
    filter_to_stations: bool = typer.Option(
        True,
        "--filter-to-stations/--no-filter-to-stations",
        help="Restrict departures and rebalancing events to fixed stations listed in --station-info.",
    ),
    departures_output: Path = typer.Option(
        Path("data/processed/simulation_departures.parquet"),
        "--departures-output",
        help="Output parquet with per-bin departure intensities.",
    ),
    inventory_output: Path = typer.Option(
        Path("data/processed/simulation_initial_inventory.parquet"),
        "--inventory-output",
        help="Output parquet with initial station inventory and capacities.",
    ),
    rebalancing_output: Path = typer.Option(
        Path("data/processed/simulation_rebalancing_events.parquet"),
        "--rebalance-output",
        help="Output parquet with rebalancing adjustments.",
    ),
) -> None:
    granularity = time_granularity.lower()

    # Demand departures
    if not trips_path.exists():
        raise FileNotFoundError(f"Trips file not found: {trips_path}")
    trips = pd.read_parquet(trips_path)
    required_trip_cols = {"origin_station_id", "estimated_departure_time"}
    if not required_trip_cols.issubset(trips.columns):
        missing = required_trip_cols - set(trips.columns)
        raise KeyError(f"Trips parquet missing columns: {missing}")
    trips = trips.copy()
    trips["origin_station_id"] = trips["origin_station_id"].astype(str)
    known_stations: Optional[set[str]] = None
    if filter_to_stations and station_info_path.exists():
        meta_ids = pd.read_parquet(station_info_path, columns=["station_id"])["station_id"].astype(str)
        known_stations = set(meta_ids)
        before_trips = len(trips)
        trips = trips.loc[trips["origin_station_id"].isin(known_stations)].copy()
        typer.echo(f"Filtered departures to fixed stations: {before_trips} -> {len(trips)} trips")
    dep_ts = pd.to_datetime(trips["estimated_departure_time"], utc=True)

    if cyclic_day:
        n_days = max(1, int(dep_ts.dt.floor("1D").nunique()))
        tod_offset = (dep_ts - dep_ts.dt.floor("1D")).dt.floor(granularity)
        trips["time_bin"] = CANONICAL_DAY + tod_offset
        departures = (
            trips.groupby(["time_bin", "origin_station_id"], as_index=False)
            .size()
            .rename(columns={"origin_station_id": "station_id", "size": "departures"})
        )
        departures["departures"] = departures["departures"].astype(float) / float(n_days)
    else:
        trips["time_bin"] = dep_ts.dt.floor(granularity)
        departures = (
            trips.groupby(["time_bin", "origin_station_id"], as_index=False)
            .size()
            .rename(columns={"origin_station_id": "station_id", "size": "departures"})
        )
    ensure_directory(departures_output.parent)
    departures.to_parquet(departures_output, index=False)

    # Initial inventory: prefer explicit path, else Parquet store, else legacy processed counts
    counts: Optional[pd.DataFrame] = None
    if station_counts_path is not None:
        if not station_counts_path.exists():
            raise FileNotFoundError(f"Station counts not found: {station_counts_path}")
        counts = pd.read_parquet(station_counts_path)
    else:
        counts = _load_parquet_station_inventory(parquet_dir, tier=tier)
        if counts is None:
            legacy_counts = Path("data/processed/gbfs_maps_station_counts.parquet")
            if not legacy_counts.exists():
                raise FileNotFoundError("Neither data/parquet/gbfs_station_status nor legacy station counts found.")
            counts = pd.read_parquet(legacy_counts)

    required_count_cols = {"timestamp", "station_id", "source", "count"}
    if not required_count_cols.issubset(counts.columns):
        missing = required_count_cols - set(counts.columns)
        raise KeyError(f"Station counts missing columns: {missing}")

    snapshot_source = snapshot_source.strip().upper()
    if snapshot_source not in {"GBFS", "MAPS", "BOTH"}:
        raise ValueError("snapshot_source must be one of GBFS, MAPS, BOTH")
    if snapshot_source != "BOTH":
        counts = counts.loc[counts["source"].str.upper() == snapshot_source].copy()
    else:
        counts = counts.copy()
    counts["timestamp"] = pd.to_datetime(counts["timestamp"], utc=True)
    counts["station_id"] = counts["station_id"].astype(str)
    if counts.empty:
        raise ValueError("No station counts available after filtering; cannot set initial inventory.")

    strategy = inventory_strategy.strip().lower()
    if strategy == "first":
        base_snapshot = counts.sort_values("timestamp").groupby("station_id", as_index=False).first()
        snapshot_time_col = base_snapshot["timestamp"].copy()
    elif strategy == "last":
        base_snapshot = counts.sort_values("timestamp", ascending=False).groupby("station_id", as_index=False).first()
        snapshot_time_col = base_snapshot["timestamp"].copy()
    elif strategy in {"mean", "average", "avg"}:
        base_snapshot = counts.groupby("station_id", as_index=False)["count"].mean()
        base_snapshot["timestamp"] = pd.NaT
        snapshot_time_col = base_snapshot["timestamp"].copy()
    elif strategy == "median":
        base_snapshot = counts.groupby("station_id", as_index=False)["count"].median()
        base_snapshot["timestamp"] = pd.NaT
        snapshot_time_col = base_snapshot["timestamp"].copy()
    else:
        raise ValueError("inventory_strategy must be one of first, last, mean, median")

    base_snapshot = base_snapshot.rename(columns={"count": "bikes"})

    capacities = pd.DataFrame()
    if station_info_path.exists():
        station_meta = pd.read_parquet(station_info_path)
        if {"station_id", "capacity"}.issubset(station_meta.columns):
            capacities = station_meta[["station_id", "capacity"]].copy()
            capacities["station_id"] = capacities["station_id"].astype(str)

    initial_inventory = base_snapshot.merge(capacities, on="station_id", how="left")
    initial_inventory["snapshot_time"] = snapshot_time_col
    initial_inventory["inventory_strategy"] = strategy
    initial_inventory["snapshot_source"] = snapshot_source
    ensure_directory(inventory_output.parent)
    initial_inventory.to_parquet(inventory_output, index=False)

    # Rebalancing adjustments (map to canonical day by time-of-day if cyclic_day)
    if rebalancing_events_path.exists():
        reb = pd.read_parquet(rebalancing_events_path)
        required_reb_cols = {"timestamp", "station_id", "change"}
        if not required_reb_cols.issubset(reb.columns):
            missing = required_reb_cols - set(reb.columns)
            raise KeyError(f"Rebalancing events missing columns: {missing}")
        reb = reb.copy()
        reb_ts = pd.to_datetime(reb["timestamp"], utc=True)
        if cyclic_day:
            reb["timestamp"] = CANONICAL_DAY + (reb_ts - reb_ts.dt.floor("1D"))
        else:
            reb["timestamp"] = reb_ts
        reb["station_id"] = reb["station_id"].astype(str)
        if known_stations is not None:
            reb = reb.loc[reb["station_id"].isin(known_stations)].copy()
        reb = reb.rename(columns={"change": "delta"})
    else:
        reb = pd.DataFrame(columns=["timestamp", "station_id", "delta"])
    ensure_directory(rebalancing_output.parent)
    reb.to_parquet(rebalancing_output, index=False)

    typer.echo(
        f"Prepared departures ({len(departures)} rows, cyclic_day={cyclic_day}), "
        f"initial inventory ({len(initial_inventory)} stations, strategy={strategy}), "
        f"and rebalancing events ({len(reb)} rows)."
    )


if __name__ == "__main__":
    app()
