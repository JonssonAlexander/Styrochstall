"""Unit tests for multi-signal station siting and expansion analysis."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from styrstell.analysis import (
    SitingConfig,
    equirectangular_xy,
    score_station_candidates,
    select_top_candidates,
)


def _stations_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"station_id": "A", "name": "Station A", "lat": 57.7000, "lon": 11.9600, "capacity": 20},
            {"station_id": "B", "name": "Station B", "lat": 57.7000, "lon": 11.9850, "capacity": 20},
        ]
    )


def test_single_bike_jitter_counts_as_one_unique_bike() -> None:
    stations = _stations_df()
    # Place 50 observations of ONE bike vs 10 distinct bikes ~750m east of Station A (midpoint toward B)
    mid_lat, mid_lon = 57.7000, 11.9725
    rows = []
    for i in range(50):
        x, y = equirectangular_xy(mid_lat + (i % 5) * 1e-4, mid_lon + (i % 3) * 1e-4)
        rows.append({"bike_id": "jitter_bike", "lat": mid_lat + (i % 5) * 1e-4, "lon": mid_lon + (i % 3) * 1e-4, "date": date(2025, 10, 1 + (i % 10)), "x": float(x), "y": float(y)})
    # Separate hotspot ~750m north of A with 10 unique bikes
    north_lat, north_lon = 57.7070, 11.9600
    for i in range(10):
        x, y = equirectangular_xy(north_lat, north_lon)
        rows.append({"bike_id": f"b{i}", "lat": north_lat, "lon": north_lon, "date": date(2025, 10, 1 + i), "x": float(x), "y": float(y)})
    floating = pd.DataFrame(rows)

    cfg = SitingConfig(min_unique_bikes=1, min_corridor_score=2.0, grid_spacing_m=150.0, top_k=5)
    cands, _ = score_station_candidates(stations, floating, config=cfg)

    nx, ny = equirectangular_xy(north_lat, north_lon)
    mx, my = equirectangular_xy(mid_lat, mid_lon)
    c_north = cands.loc[np.hypot(cands["x"] - nx, cands["y"] - ny) < 150].sort_values("floating_unique_bikes", ascending=False).iloc[0]
    c_mid = cands.loc[np.hypot(cands["x"] - mx, cands["y"] - my) < 150].sort_values("floating_unique_bikes", ascending=False).iloc[0]

    assert c_north["floating_unique_bikes"] == 10
    assert c_mid["floating_unique_bikes"] == 1


def test_min_existing_dist_routes_nearby_bikes_to_overflow() -> None:
    stations = _stations_df()
    # 8 unique bikes parked right next to Station A (~50m away)
    near_lat, near_lon = 57.7004, 11.9600
    x, y = equirectangular_xy(near_lat, near_lon)
    floating = pd.DataFrame(
        [
            {"bike_id": f"ov{i}", "lat": near_lat, "lon": near_lon, "date": date(2025, 10, 1), "x": float(x), "y": float(y)}
            for i in range(8)
        ]
    )
    cfg = SitingConfig(min_existing_dist_m=250.0, overflow_radius_m=250.0, min_unique_bikes=3)
    cands, expansions = score_station_candidates(stations, floating, config=cfg)

    assert (cands["nearest_station_dist_m"] >= 250.0).all()
    exp_a = expansions.loc[expansions["station_id"] == "A"].iloc[0]
    assert exp_a["overflow_unique_bikes"] == 8


def test_greedy_spacing_enforces_minimum_separation() -> None:
    df = pd.DataFrame(
        [
            {"x": 0.0, "y": 0.0, "need_score": 0.99},
            {"x": 150.0, "y": 0.0, "need_score": 0.95},  # too close to #1
            {"x": 400.0, "y": 0.0, "need_score": 0.90},  # valid #2
            {"x": 550.0, "y": 0.0, "need_score": 0.85},  # too close to #2
            {"x": 850.0, "y": 0.0, "need_score": 0.80},  # valid #3
        ]
    )
    selected = select_top_candidates(df, top_k=3, min_spacing_m=350.0)
    picked = selected.loc[selected["selected_rank"].notna()].sort_values("selected_rank")
    assert len(picked) == 3
    xs = picked["x"].to_numpy()
    assert np.all(np.diff(xs) >= 350.0)
