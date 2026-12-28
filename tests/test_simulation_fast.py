"""Unit tests for vectorized aggregates, Markov chain, and Monte Carlo simulator."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from styrstell.simulation.markov import MarkovChainBuilder
from styrstell.simulation.monte_carlo import MonteCarloSimulator, aggregate_stockout_probabilities
from styrstell.simulation.travel_time import CachedTravelTimeProvider
from styrstell.trips.aggregates import build_edge_list, build_od_matrix, build_travel_time_distribution


def test_vectorized_aggregates_match_expected() -> None:
    t0 = datetime(2025, 10, 1, 8, 15, tzinfo=timezone.utc)
    trips = pd.DataFrame(
        [
            {"bike_id": "1", "origin_station_id": "A", "destination_station_id": "B", "estimated_departure_time": t0, "duration_seconds": 600.0, "distance_km": 2.0},
            {"bike_id": "2", "origin_station_id": "A", "destination_station_id": "B", "estimated_departure_time": t0 + timedelta(minutes=5), "duration_seconds": 1200.0, "distance_km": 2.4},
            {"bike_id": "3", "origin_station_id": "B", "destination_station_id": "A", "estimated_departure_time": t0 + timedelta(hours=2), "duration_seconds": 900.0, "distance_km": 2.1},
        ]
    )
    edges = build_edge_list(trips)
    assert len(edges) == 2
    ab = edges.loc[(edges["origin_station_id"] == "A") & (edges["destination_station_id"] == "B")].iloc[0]
    assert ab["trip_count"] == 2
    assert np.isclose(ab["mean_duration_minutes"], 15.0)
    assert np.isclose(ab["median_duration_minutes"], 15.0)

    od = build_od_matrix(trips)
    assert od.loc["A", "B"] == 2
    assert od.loc["B", "A"] == 1

    dist = build_travel_time_distribution(trips)
    assert set(dist["hour"]) == {8, 10}
    h8 = dist.loc[dist["hour"] == 8].iloc[0]
    assert np.isclose(h8["mean_minutes"], 15.0)
    assert np.isclose(h8["p50"], 15.0)


def test_vectorized_markov_and_monte_carlo() -> None:
    t0 = pd.Timestamp("2025-10-01 08:00:00", tz="UTC")
    t1 = pd.Timestamp("2025-10-01 09:00:00", tz="UTC")
    od = pd.DataFrame(
        [
            {"slot_start": t0, "origin": "A", "destination": "B", "flow": 8.0, "probability": 0.8},
            {"slot_start": t0, "origin": "A", "destination": "C", "flow": 2.0, "probability": 0.2},
            {"slot_start": t0, "origin": "B", "destination": "A", "flow": 5.0, "probability": 1.0},
            {"slot_start": t1, "origin": "A", "destination": "B", "flow": 4.0, "probability": 1.0},
        ]
    )
    chain = MarkovChainBuilder(time_granularity="1h", smoothing=0.05, ensure_self_loops=True).fit(
        od, station_ids=["A", "B", "C"]
    )
    assert len(chain.station_ids) == 3
    assert len(chain.time_bins) == 2

    # Every (time_bin, origin) row must sum to 1.0
    sums = chain.transitions.groupby(["time_bin", "origin"])["probability"].sum()
    assert np.allclose(sums.to_numpy(), 1.0, atol=1e-9)

    rng = np.random.default_rng(123)
    samples = [chain.sample_destination("A", t0, rng) for _ in range(100)]
    assert set(samples).issubset({"A", "B", "C"})
    assert samples.count("B") > samples.count("C")

    departures = pd.DataFrame(
        [
            {"time_bin": t0, "station_id": "A", "departures": 4.0},
            {"time_bin": t0, "station_id": "B", "departures": 2.0},
            {"time_bin": t1, "station_id": "A", "departures": 3.0},
        ]
    )
    inventory = pd.DataFrame(
        [
            {"station_id": "A", "bikes": 3, "capacity": 10},
            {"station_id": "B", "bikes": 5, "capacity": 10},
            {"station_id": "C", "bikes": 5, "capacity": 10},
        ]
    )
    rebalancing = pd.DataFrame(
        [{"timestamp": t0 + timedelta(minutes=30), "station_id": "A", "delta": 4}]
    )
    provider = CachedTravelTimeProvider(
        time_granularity="1h",
        coordinates={"A": (57.70, 11.97), "B": (57.71, 11.98), "C": (57.72, 11.99)},
    )
    sim = MonteCarloSimulator(
        chain=chain,
        departures=departures,
        initial_inventory=inventory,
        travel_provider=provider,
        rebalancing_events=rebalancing,
        time_granularity="1h",
        low_stock_threshold=1,
        demand_mode="poisson",
        random_seed=42,
    )
    outcomes, inv_log = sim.simulate(25, "demand_with_refill", log_inventory=True)
    assert len(outcomes) == 25 * 3
    assert inv_log is not None and not inv_log.empty

    probs = aggregate_stockout_probabilities(outcomes, chain, "1h", cumulative=True, inventory_log=inv_log)
    assert len(probs) == 3 * 2
    assert (probs["stockout_probability"] >= 0.0).all()
    assert (probs["stockout_probability"] <= 1.0).all()
    assert probs["mean_bikes"].notna().all()
