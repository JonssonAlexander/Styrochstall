"""Fast Monte Carlo simulation over cached Markov transitions and travel times."""
from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from .markov import MarkovChain
from .travel_time import TravelTimeProvider, ensure_positive_duration

SimulationScenario = Literal["demand_only", "demand_with_refill"]
_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def _to_utc_ns(ts: pd.Timestamp) -> int:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return int((t - _EPOCH) // pd.Timedelta(nanoseconds=1))


@dataclass
class SimulationOutcome:
    scenario: SimulationScenario
    replication: int
    station_id: str
    stockout_time: Optional[pd.Timestamp]
    stockout_occurred: bool
    truncated_departures: int


class MonteCarloSimulator:
    """Runs Monte Carlo simulations using MAPS-based Markov transitions."""

    def __init__(
        self,
        chain: MarkovChain,
        departures: pd.DataFrame,
        initial_inventory: pd.DataFrame,
        travel_provider: TravelTimeProvider,
        rebalancing_events: pd.DataFrame,
        time_granularity: str,
        low_stock_threshold: int = 1,
        demand_mode: str = "fixed",
        random_seed: Optional[int] = None,
    ) -> None:
        self.chain = chain
        self.time_bins = sorted(
            pd.Timestamp(t).tz_localize("UTC") if pd.Timestamp(t).tzinfo is None else pd.Timestamp(t).tz_convert("UTC")
            for t in chain.time_bins
        )
        self.time_granularity = time_granularity.lower()
        self.bin_offset = pd.to_timedelta(self.time_granularity)
        self.bin_ns = int(self.bin_offset // pd.Timedelta(nanoseconds=1))
        self.low_stock_threshold = low_stock_threshold
        self.travel_provider = travel_provider
        self.rng = np.random.default_rng(random_seed)
        demand_mode = demand_mode.lower()
        if demand_mode not in {"fixed", "poisson"}:
            raise ValueError("demand_mode must be 'fixed' or 'poisson'")
        self.demand_mode = demand_mode

        # Pre-compute per-bin metadata once across all replications
        provider_gran = getattr(travel_provider, "time_granularity", self.time_granularity)
        self._bin_meta: List[Tuple[pd.Timestamp, pd.Timestamp, int, int, str]] = [
            (
                b,
                b + self.bin_offset,
                _to_utc_ns(b),
                _to_utc_ns(b + self.bin_offset),
                b.floor(provider_gran).time().isoformat(timespec="minutes"),
            )
            for b in self.time_bins
        ]

        # Pre-index non-zero departure rates by bin index for fast iteration
        departures_local = departures.copy()
        departures_local["time_bin"] = pd.to_datetime(departures_local["time_bin"], utc=True)
        departures_local["station_id"] = departures_local["station_id"].astype(str)
        self.lambda_lookup: Dict[Tuple[pd.Timestamp, str], float] = {
            (tb, sid): float(dep)
            for tb, sid, dep in zip(
                departures_local["time_bin"],
                departures_local["station_id"],
                departures_local["departures"],
            )
        }
        self._bin_active_rates: List[List[Tuple[str, float]]] = [
            [
                (sid, self.lambda_lookup[(b, sid)])
                for sid in chain.station_ids
                if self.lambda_lookup.get((b, sid), 0.0) > 0.0
            ]
            for b in self.time_bins
        ]

        inventory = initial_inventory.copy()
        inventory["station_id"] = inventory["station_id"].astype(str)
        self.initial_bikes: Dict[str, int] = {
            sid: int(bikes) if pd.notna(bikes) else 0
            for sid, bikes in zip(inventory["station_id"], inventory["bikes"])
        }
        if "capacity" in inventory.columns:
            self.capacity: Dict[str, Optional[int]] = {
                sid: int(cap) if pd.notna(cap) else None
                for sid, cap in zip(inventory["station_id"], inventory["capacity"])
            }
        else:
            self.capacity = {}
        for station_id in chain.station_ids:
            self.initial_bikes.setdefault(station_id, 0)
            self.capacity.setdefault(station_id, None)

        # Pre-extract rebalancing events as plain tuples (ts_ns, station_id, int_delta, ts)
        if rebalancing_events is not None and not rebalancing_events.empty:
            reb = rebalancing_events.copy()
            reb["timestamp"] = pd.to_datetime(reb["timestamp"], utc=True)
            reb["station_id"] = reb["station_id"].astype(str)
            reb = reb.sort_values("timestamp")
            self._reb_tuples: List[Tuple[int, str, int, pd.Timestamp]] = [
                (_to_utc_ns(ts), sid, int(delta), ts)
                for ts, sid, delta in zip(reb["timestamp"], reb["station_id"], reb["delta"])
            ]
        else:
            self._reb_tuples = []

        # Warm Markov CDF cache once before replications
        self.chain._ensure_caches()

    def _sample_departure_count(self, lam: float) -> int:
        if lam <= 0:
            return 0
        if self.demand_mode == "fixed":
            return int(round(lam))
        return int(self.rng.poisson(lam))

    def simulate(
        self,
        num_replications: int,
        scenario: SimulationScenario,
        log_inventory: bool = False,
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        outcomes: List[dict] = []
        inventory_records: Optional[List[dict]] = [] if log_inventory else None
        if not self.time_bins:
            raise ValueError("No time bins available in the Markov chain.")

        for rep in range(num_replications):
            rep_outcomes, rep_inventory = self._simulate_single(rep, scenario, log_inventory)
            outcomes.extend(rep_outcomes)
            if log_inventory and inventory_records is not None and rep_inventory is not None:
                inventory_records.extend(rep_inventory)

        outcome_df = pd.DataFrame(outcomes)
        inventory_df = pd.DataFrame(inventory_records) if log_inventory else None
        return outcome_df, inventory_df

    def _simulate_single(
        self,
        replication: int,
        scenario: SimulationScenario,
        log_inventory: bool,
    ) -> Tuple[List[dict], Optional[List[dict]]]:
        state = dict(self.initial_bikes)
        capacity = self.capacity
        truncated_departures = {station: 0 for station in state}
        stockout_ns: Dict[str, Optional[int]] = {station: None for station in state}
        low_thresh = self.low_stock_threshold

        inventory_records: Optional[List[dict]] = [] if log_inventory else None
        arrival_heap: List[Tuple[int, int, str]] = []
        event_counter = 0

        reb_tuples = self._reb_tuples
        reb_index = 0
        total_reb = len(reb_tuples)
        use_refill = scenario == "demand_with_refill"

        start_time = self.time_bins[0]
        start_ns = self._bin_meta[0][2]
        for station, bikes in state.items():
            if bikes <= low_thresh:
                stockout_ns[station] = start_ns
            if log_inventory and inventory_records is not None:
                inventory_records.append(
                    {
                        "scenario": scenario,
                        "replication": replication,
                        "station_id": station,
                        "time_bin": start_time,
                        "bikes": bikes,
                    }
                )

        rng = self.rng
        sample_dest = self.chain.sample_destination
        get_minutes_fast = self.travel_provider.get_minutes_fast
        bin_ns = self.bin_ns

        for (bin_start, bin_end, bin_start_ns, bin_end_ns, time_key), active_rates in zip(
            self._bin_meta, self._bin_active_rates
        ):
            # Process arrivals up to bin start
            while arrival_heap and arrival_heap[0][0] <= bin_start_ns:
                _, _, dest_id = heapq.heappop(arrival_heap)
                new_val = state.get(dest_id, 0) + 1
                cap = capacity.get(dest_id)
                if cap is not None and new_val > cap:
                    new_val = cap
                state[dest_id] = new_val

            if use_refill:
                while reb_index < total_reb and reb_tuples[reb_index][0] <= bin_start_ns:
                    r_ns, r_sid, r_delta, _ = reb_tuples[reb_index]
                    new_val = state.get(r_sid, 0) + r_delta
                    cap = capacity.get(r_sid)
                    if cap is not None:
                        new_val = min(new_val, cap)
                    state[r_sid] = new_val
                    if stockout_ns.get(r_sid) is None and new_val <= low_thresh:
                        stockout_ns[r_sid] = r_ns
                    reb_index += 1

            # Generate departures for stations with non-zero demand
            for station, lam in active_rates:
                departures = self._sample_departure_count(lam)
                if departures <= 0:
                    continue
                for _ in range(departures):
                    dep_ns = bin_start_ns + int(rng.random() * bin_ns)
                    cur_bikes = state[station]
                    if cur_bikes <= 0:
                        truncated_departures[station] += 1
                        if stockout_ns[station] is None:
                            stockout_ns[station] = dep_ns
                        continue
                    cur_bikes -= 1
                    state[station] = cur_bikes
                    if stockout_ns[station] is None and cur_bikes <= low_thresh:
                        stockout_ns[station] = dep_ns
                    destination = sample_dest(station, bin_start, rng)
                    travel_minutes = ensure_positive_duration(get_minutes_fast(station, destination, time_key))
                    arr_ns = dep_ns + int(travel_minutes * 60_000_000_000)
                    event_counter += 1
                    heapq.heappush(arrival_heap, (arr_ns, event_counter, destination))

            if use_refill:
                while reb_index < total_reb and reb_tuples[reb_index][0] <= bin_end_ns:
                    r_ns, r_sid, r_delta, _ = reb_tuples[reb_index]
                    new_val = state.get(r_sid, 0) + r_delta
                    cap = capacity.get(r_sid)
                    if cap is not None:
                        new_val = min(new_val, cap)
                    state[r_sid] = new_val
                    if stockout_ns.get(r_sid) is None and new_val <= low_thresh:
                        stockout_ns[r_sid] = r_ns
                    reb_index += 1

            # Process arrivals up to bin end
            while arrival_heap and arrival_heap[0][0] <= bin_end_ns:
                _, _, dest_id = heapq.heappop(arrival_heap)
                new_val = state.get(dest_id, 0) + 1
                cap = capacity.get(dest_id)
                if cap is not None and new_val > cap:
                    new_val = cap
                state[dest_id] = new_val

            if log_inventory and inventory_records is not None:
                for station, bikes in state.items():
                    inventory_records.append(
                        {
                            "scenario": scenario,
                            "replication": replication,
                            "station_id": station,
                            "time_bin": bin_end,
                            "bikes": bikes,
                        }
                    )

        outcomes = [
            {
                "scenario": scenario,
                "replication": replication,
                "station_id": station,
                "stockout_time": pd.Timestamp(stockout_ns[station], tz="UTC") if stockout_ns[station] is not None else pd.NaT,
                "stockout_occurred": stockout_ns[station] is not None,
                "truncated_departures": truncated_departures[station],
            }
            for station in self.chain.station_ids
        ]
        return outcomes, inventory_records


def aggregate_stockout_probabilities(
    outcomes: pd.DataFrame,
    chain: MarkovChain,
    time_granularity: str,
    *,
    cumulative: bool = True,
    inventory_log: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Vectorized computation of stockout probabilities (and mean bikes) per station/time bin."""

    if outcomes.empty:
        return pd.DataFrame(columns=["scenario", "time_bin", "station_id", "stockout_probability"])

    time_bins = sorted(
        pd.Timestamp(t).tz_localize("UTC") if pd.Timestamp(t).tzinfo is None else pd.Timestamp(t).tz_convert("UTC")
        for t in chain.time_bins
    )
    offset = pd.to_timedelta(time_granularity.lower())
    bin_starts_ns = np.asarray([_to_utc_ns(b) for b in time_bins], dtype=np.int64)
    bin_ends_ns = np.asarray([_to_utc_ns(b + offset) for b in time_bins], dtype=np.int64)

    out = outcomes.copy()
    st_times = pd.to_datetime(out["stockout_time"], utc=True, errors="coerce")
    has_st = st_times.notna().to_numpy()
    st_ns = np.where(has_st, ((st_times - _EPOCH) // pd.Timedelta(nanoseconds=1)).fillna(0).to_numpy(dtype=np.int64), np.iinfo(np.int64).max)
    out["_st_ns"] = st_ns

    frames: List[pd.DataFrame] = []
    for (scenario, station_id), group in out.groupby(["scenario", "station_id"], sort=False):
        vals = group["_st_ns"].to_numpy(dtype=np.int64)[:, None]  # (R, 1)
        if cumulative:
            probs = (vals <= bin_ends_ns[None, :]).mean(axis=0)
        else:
            probs = ((vals >= bin_starts_ns[None, :]) & (vals < bin_ends_ns[None, :])).mean(axis=0)
        frames.append(
            pd.DataFrame(
                {
                    "scenario": scenario,
                    "station_id": str(station_id),
                    "time_bin": time_bins,
                    "stockout_probability": probs.astype(float),
                }
            )
        )

    result = pd.concat(frames, ignore_index=True)

    if inventory_log is not None and not inventory_log.empty:
        inv = inventory_log.copy()
        inv["time_bin"] = pd.to_datetime(inv["time_bin"], utc=True)
        inv["station_id"] = inv["station_id"].astype(str)
        inv_mean = (
            inv.groupby(["scenario", "station_id", "time_bin"], as_index=False)["bikes"]
            .mean()
            .rename(columns={"bikes": "mean_bikes"})
        )
        result = result.merge(inv_mean, on=["scenario", "station_id", "time_bin"], how="left")
    else:
        result["mean_bikes"] = np.nan

    return result
