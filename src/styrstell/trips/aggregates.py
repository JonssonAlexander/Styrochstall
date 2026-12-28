"""Vectorized aggregations for observed trip products."""
from __future__ import annotations

import pandas as pd

EDGE_EXPORT_COLUMNS = ["origin", "destination", "weight", "distance_km", "mean_duration_minutes"]


def build_edge_list(trips: pd.DataFrame) -> pd.DataFrame:
    """Aggregate trips into an edge list with summary statistics."""

    if trips.empty:
        return pd.DataFrame(columns=[
            "origin_station_id",
            "destination_station_id",
            "trip_count",
            "mean_duration_minutes",
            "median_duration_minutes",
            "mean_distance_km",
        ])
    aggregated = (
        trips.groupby(["origin_station_id", "destination_station_id"], as_index=False)
        .agg(
            trip_count=("bike_id", "count"),
            mean_duration_seconds=("duration_seconds", "mean"),
            median_duration_seconds=("duration_seconds", "median"),
            mean_distance_km=("distance_km", "mean"),
        )
    )
    aggregated["mean_duration_minutes"] = aggregated.pop("mean_duration_seconds") / 60.0
    aggregated["median_duration_minutes"] = aggregated.pop("median_duration_seconds") / 60.0
    aggregated["mean_distance_km"] = pd.to_numeric(aggregated["mean_distance_km"], errors="coerce")
    return aggregated[
        [
            "origin_station_id",
            "destination_station_id",
            "trip_count",
            "mean_duration_minutes",
            "median_duration_minutes",
            "mean_distance_km",
        ]
    ]


def build_od_matrix(trips: pd.DataFrame) -> pd.DataFrame:
    """Create a station x station OD matrix of trip counts."""

    if trips.empty:
        return pd.DataFrame()
    counts = (
        trips.groupby(["origin_station_id", "destination_station_id"])
        .size()
        .unstack(fill_value=0)
    )
    return counts.sort_index().sort_index(axis=1)


def build_travel_time_distribution(trips: pd.DataFrame) -> pd.DataFrame:
    """Compute hourly travel-time quantiles and averages using vectorized groupby."""

    if trips.empty:
        return pd.DataFrame(columns=["hour", "mean_minutes", "p50", "p80", "p95"])
    durations_minutes = pd.to_numeric(trips["duration_seconds"], errors="coerce") / 60.0
    departure_times = pd.to_datetime(trips["estimated_departure_time"], utc=True)
    df = pd.DataFrame({"hour": departure_times.dt.hour, "duration": durations_minutes}).dropna(subset=["duration"])
    if df.empty:
        return pd.DataFrame(columns=["hour", "mean_minutes", "p50", "p80", "p95"])

    means = df.groupby("hour")["duration"].mean().rename("mean_minutes")
    quantiles = df.groupby("hour")["duration"].quantile([0.5, 0.8, 0.95]).unstack()
    quantiles = quantiles.rename(columns={0.5: "p50", 0.8: "p80", 0.95: "p95"})
    distribution = pd.concat([means, quantiles], axis=1).reset_index()
    return distribution[["hour", "mean_minutes", "p50", "p80", "p95"]].sort_values("hour").reset_index(drop=True)


def export_edge_list_for_visualization(edge_list: pd.DataFrame) -> pd.DataFrame:
    """Format the edge list for existing OD visualization code."""

    if edge_list.empty:
        return pd.DataFrame(columns=EDGE_EXPORT_COLUMNS)
    return edge_list.rename(
        columns={
            "origin_station_id": "origin",
            "destination_station_id": "destination",
            "trip_count": "weight",
            "mean_distance_km": "distance_km",
            "mean_duration_minutes": "mean_duration_minutes",
        }
    )[EDGE_EXPORT_COLUMNS]
