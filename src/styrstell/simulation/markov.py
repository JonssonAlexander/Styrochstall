"""Vectorized utilities for building and sampling Markov transition models."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from styrstell.simulation.travel_time import (
    TravelTimeProvider,
    ensure_positive_duration,
)


def _normalize_utc(ts: pd.Timestamp) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        return t.tz_localize("UTC")
    return t.tz_convert("UTC")


@dataclass
class MarkovChain:
    """Sparse/indexed time-dependent transition model for station-to-station flows."""

    transitions: pd.DataFrame
    station_ids: List[str]
    time_bins: List[pd.Timestamp]
    metadata: dict
    _vector_cache: Dict[Tuple[pd.Timestamp, str], pd.Series] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _cdf_cache: Dict[Tuple[pd.Timestamp, str], Tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _uniform_stations: Optional[np.ndarray] = field(
        default=None, init=False, repr=False, compare=False
    )
    _uniform_cdf: Optional[np.ndarray] = field(
        default=None, init=False, repr=False, compare=False
    )
    _cache_ready: bool = field(default=False, init=False, repr=False, compare=False)

    def _ensure_caches(self) -> None:
        if self._cache_ready:
            return
        self._vector_cache.clear()
        self._cdf_cache.clear()
        stations_arr = np.asarray(self.station_ids, dtype=object)
        n_st = len(stations_arr)
        self._uniform_stations = stations_arr
        self._uniform_cdf = np.linspace(1.0 / n_st, 1.0, n_st) if n_st > 0 else np.array([], dtype=np.float64)

        if not self.transitions.empty:
            df = self.transitions
            tb = pd.to_datetime(df["time_bin"], utc=True)
            origins = df["origin"].astype(str).to_numpy()
            dests = df["destination"].astype(str).to_numpy()
            probs = df["probability"].to_numpy(dtype=np.float64)

            # Group using a fast index dictionary over sorted (time_bin, origin)
            tb_vals = tb.to_numpy()
            # Normalize unique time bins once
            unique_tb = {t: _normalize_utc(t) for t in pd.unique(tb)}
            tb_norm = [unique_tb[t] for t in tb]

            # Build per (tb, origin) slices
            buckets: Dict[Tuple[pd.Timestamp, str], Tuple[List[str], List[float]]] = {}
            for t_key, orig, dest, p in zip(tb_norm, origins, dests, probs):
                key = (t_key, orig)
                entry = buckets.get(key)
                if entry is None:
                    buckets[key] = ([dest], [float(p)])
                else:
                    entry[0].append(dest)
                    entry[1].append(float(p))

            for key, (d_list, p_list) in buckets.items():
                p_arr = np.asarray(p_list, dtype=np.float64)
                p_sum = p_arr.sum()
                if p_sum > 0:
                    cdf = np.cumsum(p_arr) / p_sum
                    cdf[-1] = 1.0
                    self._cdf_cache[key] = (np.asarray(d_list, dtype=object), cdf)
                else:
                    self._cdf_cache[key] = (stations_arr, self._uniform_cdf)
                self._vector_cache[key] = pd.Series(p_arr, index=d_list, dtype=float)

        self._cache_ready = True

    def transition_vector(self, origin: str, when: pd.Timestamp | None = None) -> pd.Series:
        """Return the transition probabilities for a station at a given time."""

        self._ensure_caches()
        when_ts = _normalize_utc(self.time_bins[0] if when is None else when)
        series = self._vector_cache.get((when_ts, str(origin)))
        if series is None:
            return pd.Series(
                1.0 / len(self.station_ids), index=self.station_ids, dtype=float
            )
        return series.reindex(self.station_ids, fill_value=0.0).astype(float)

    def sample_destination(
        self,
        origin: str,
        when: pd.Timestamp,
        rng: np.random.Generator,
    ) -> str:
        """O(log N) cached CDF destination sampling for Monte Carlo loops."""

        self._ensure_caches()
        when_ts = _normalize_utc(when)
        entry = self._cdf_cache.get((when_ts, str(origin)))
        if entry is None:
            dests = self._uniform_stations
            cdf = self._uniform_cdf
        else:
            dests, cdf = entry
        if dests is None or len(dests) == 0:
            return str(origin)
        idx = int(np.searchsorted(cdf, rng.random(), side="right"))
        if idx >= len(dests):
            idx = len(dests) - 1
        return str(dests[idx])

    def iter_transitions(self) -> Iterator[pd.DataFrame]:
        """Iterate over transition slices grouped by time bin."""

        for _, frame in self.transitions.groupby("time_bin", sort=True):
            yield frame.reset_index(drop=True)

    def to_parquet(self, path: Path) -> None:
        """Serialize the transition table alongside metadata."""

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path = path.with_suffix(".json")
        self.transitions.to_parquet(path, index=False, compression="zstd")
        metadata_path.write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")

    @classmethod
    def from_parquet(cls, path: Path) -> "MarkovChain":
        path = Path(path)
        transitions = pd.read_parquet(path)
        metadata_path = path.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        station_ids = sorted(
            set(transitions["origin"].astype(str)).union(transitions["destination"].astype(str))
        )
        time_bins = sorted(_normalize_utc(t) for t in pd.to_datetime(transitions["time_bin"].unique(), utc=True))
        return cls(transitions, station_ids, time_bins, metadata)


class MarkovChainBuilder:
    """Construct a time-dependent Markov chain from observed OD data using vectorized NumPy."""

    def __init__(
        self,
        time_granularity: str | None = "1h",
        smoothing: float = 0.05,
        ensure_self_loops: bool = True,
    ) -> None:
        self.time_granularity = time_granularity.lower() if time_granularity else None
        self.smoothing = smoothing
        self.ensure_self_loops = ensure_self_loops

    def fit(
        self,
        od: pd.DataFrame,
        station_ids: Optional[Sequence[str]] = None,
    ) -> MarkovChain:
        """Build the transition table from a tidy OD probability dataset."""

        if od.empty:
            raise ValueError("Observed OD table is empty; cannot build Markov chain")

        frame = od.copy()
        frame["origin"] = frame["origin"].astype(str)
        frame["destination"] = frame["destination"].astype(str)
        frame["slot_start"] = pd.to_datetime(frame["slot_start"], utc=True)

        if self.time_granularity:
            frame["time_bin"] = frame["slot_start"].dt.floor(self.time_granularity)
        else:
            frame["time_bin"] = frame["slot_start"].min()

        observed_ids = set(frame["origin"].unique()).union(frame["destination"].unique())
        if station_ids is None:
            station_ids = sorted(observed_ids)
        else:
            station_ids = sorted(set(str(s) for s in station_ids).union(observed_ids))

        transitions = self._build_transitions(frame, station_ids)
        time_bins = sorted(_normalize_utc(t) for t in transitions["time_bin"].drop_duplicates())
        metadata = {
            "time_granularity": self.time_granularity,
            "smoothing": self.smoothing,
            "ensure_self_loops": self.ensure_self_loops,
            "station_count": len(station_ids),
            "time_bin_count": len(time_bins),
        }
        return MarkovChain(transitions, list(station_ids), time_bins, metadata)

    def _build_transitions(
        self,
        frame: pd.DataFrame,
        station_ids: Sequence[str],
    ) -> pd.DataFrame:
        stations = np.asarray(list(station_ids), dtype=object)
        n_st = len(stations)
        st_to_idx = {s: i for i, s in enumerate(stations)}

        agg = frame.groupby(["time_bin", "origin", "destination"], as_index=False)["flow"].sum()
        pairs = agg[["time_bin", "origin"]].drop_duplicates().sort_values(["time_bin", "origin"]).reset_index(drop=True)
        n_pairs = len(pairs)
        pair_key_to_row = {
            (tb, orig): r for r, (tb, orig) in enumerate(zip(pairs["time_bin"], pairs["origin"]))
        }

        obs_flow = np.zeros((n_pairs, n_st), dtype=np.float64)
        row_idx = np.fromiter(
            (pair_key_to_row[(tb, orig)] for tb, orig in zip(agg["time_bin"], agg["origin"])),
            dtype=np.int64,
            count=len(agg),
        )
        col_idx = np.fromiter((st_to_idx[d] for d in agg["destination"]), dtype=np.int64, count=len(agg))
        np.add.at(obs_flow, (row_idx, col_idx), agg["flow"].to_numpy(dtype=np.float64))

        row_totals = obs_flow.sum(axis=1, keepdims=True)
        obs_prob = np.divide(obs_flow, row_totals, out=np.zeros_like(obs_flow), where=row_totals > 0)

        smoothed = obs_flow + float(self.smoothing)
        if self.ensure_self_loops:
            origin_cols = np.fromiter((st_to_idx[o] for o in pairs["origin"]), dtype=np.int64, count=n_pairs)
            self_vals = smoothed[np.arange(n_pairs), origin_cols]
            boost = float(self.smoothing) if self.smoothing > 0 else 1e-6
            smoothed[np.arange(n_pairs), origin_cols] = np.where(self_vals <= 0, self_vals + boost, self_vals)

        sm_totals = smoothed.sum(axis=1, keepdims=True)
        probs = np.divide(
            smoothed,
            sm_totals,
            out=np.full_like(smoothed, 1.0 / n_st),
            where=sm_totals > 0,
        )

        # Materialize tidy DataFrame directly via np.repeat / np.tile
        transitions = pd.DataFrame(
            {
                "time_bin": np.repeat(pairs["time_bin"].to_numpy(), n_st),
                "origin": np.repeat(pairs["origin"].to_numpy(), n_st),
                "destination": np.tile(stations, n_pairs),
                "probability": probs.ravel(),
                "observed_probability": obs_prob.ravel(),
                "observed_flow": obs_flow.ravel(),
            }
        )
        return transitions


@dataclass
class SimulatedTrip:
    path_index: int
    step_index: int
    origin: str
    destination: str
    departure_time: pd.Timestamp
    arrival_time: pd.Timestamp
    travel_minutes: float
    selection_probability: float
    travel_source: str


class MarkovSimulator:
    """Sample trips from a Markov chain with an external travel time provider."""

    def __init__(
        self,
        chain: MarkovChain,
        travel_provider: TravelTimeProvider,
        random_seed: Optional[int] = None,
    ) -> None:
        self.chain = chain
        self.travel_provider = travel_provider
        self.rng = np.random.default_rng(random_seed)

    def simulate_paths(
        self,
        origins: Sequence[str],
        steps: int,
        start_time: pd.Timestamp,
    ) -> pd.DataFrame:
        if steps <= 0:
            raise ValueError("steps must be positive")
        if not origins:
            raise ValueError("origins cannot be empty")

        start_time = _normalize_utc(start_time)
        records: List[SimulatedTrip] = []
        station_set = set(self.chain.station_ids)

        for path_idx, initial_origin in enumerate(origins):
            current_station = str(initial_origin)
            if current_station not in station_set:
                raise KeyError(f"Origin {current_station} not present in Markov chain")
            current_time = start_time

            for step_idx in range(steps):
                time_bin = self._select_time_bin(current_time)
                probs = self.chain.transition_vector(current_station, time_bin)
                if probs.sum() <= 0:
                    raise RuntimeError(f"No outbound probability mass for {current_station} at {time_bin}")
                destination = self.chain.sample_destination(current_station, time_bin, self.rng)
                selection_probability = float(probs.loc[destination])
                observation = self.travel_provider.get_minutes(current_station, destination, current_time)
                travel_minutes = ensure_positive_duration(observation.minutes)
                arrival_time = current_time + pd.to_timedelta(travel_minutes, unit="minutes")

                records.append(
                    SimulatedTrip(
                        path_index=path_idx,
                        step_index=step_idx,
                        origin=current_station,
                        destination=str(destination),
                        departure_time=current_time,
                        arrival_time=arrival_time,
                        travel_minutes=float(travel_minutes),
                        selection_probability=selection_probability,
                        travel_source=observation.source,
                    )
                )

                current_station = str(destination)
                current_time = arrival_time

        return pd.DataFrame([trip.__dict__ for trip in records])

    def _select_time_bin(self, timestamp: pd.Timestamp) -> pd.Timestamp:
        ts = _normalize_utc(timestamp)
        eligible = [t for t in self.chain.time_bins if t <= ts]
        if not eligible:
            return self.chain.time_bins[0]
        return eligible[-1]
