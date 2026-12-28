"""Travel time providers with fast cached lookups and optional Google Maps augmentation."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import pandas as pd


def _time_key(timestamp: pd.Timestamp, granularity: str) -> str:
    ts = pd.to_datetime(timestamp, utc=True)
    return ts.floor(granularity.lower()).time().isoformat(timespec="minutes")


@dataclass
class TravelTimeObservation:
    minutes: float
    source: str


class TravelTimeProvider:
    """Protocol-like base class for travel time lookup implementations."""

    def get_minutes(self, origin: str, destination: str, departure: pd.Timestamp) -> TravelTimeObservation:
        raise NotImplementedError

    def get_minutes_fast(self, origin: str, destination: str, time_key: str) -> float:
        return self.get_minutes(origin, destination, pd.Timestamp("2025-01-01", tz="UTC")).minutes


class CachedTravelTimeProvider(TravelTimeProvider):
    """Lookup travel time from a cached table with memoized haversine fallback."""

    def __init__(
        self,
        cache: Optional[pd.DataFrame] = None,
        time_granularity: str = "15min",
        fallback_minutes: float = 15.0,
        coordinates: Optional[Mapping[str, Tuple[float, float]]] = None,
        speed_kmph: float = 17.0,
    ) -> None:
        self.time_granularity = time_granularity.lower()
        self.fallback_minutes = fallback_minutes
        self._cache: Dict[Tuple[str, str, str], float] = {}
        self._haversine_cache: Dict[Tuple[str, str], float] = {}
        self.coordinates: Dict[str, Tuple[float, float]] = {}
        self.speed_kmph = speed_kmph
        if coordinates:
            self.coordinates = {
                str(station_id): (float(lat), float(lon))
                for station_id, (lat, lon) in coordinates.items()
            }
        if cache is not None and not cache.empty:
            self._ingest(cache)

    def _ingest(self, cache: pd.DataFrame) -> None:
        required = {"origin", "destination", "mean_minutes"}
        if not required.issubset(cache.columns):
            raise ValueError(f"Cache missing columns: {required - set(cache.columns)}")
        local = cache.copy()
        time_col = local.columns.intersection(["time_bin", "hour", "time_key"])
        if time_col.empty:
            local["time_key"] = "__global__"
        else:
            local = local.rename(columns={time_col[0]: "time_key"})
            local["time_key"] = local["time_key"].astype(str)
        for origin, dest, tkey, mins in zip(
            local["origin"].astype(str),
            local["destination"].astype(str),
            local["time_key"],
            local["mean_minutes"].astype(float),
        ):
            self._cache[(origin, dest, tkey)] = mins

    def to_frame(self) -> pd.DataFrame:
        rows = [
            {
                "origin": origin,
                "destination": destination,
                "time_key": time_key,
                "mean_minutes": minutes,
            }
            for (origin, destination, time_key), minutes in self._cache.items()
        ]
        return pd.DataFrame(rows)

    def get_minutes_fast(self, origin: str, destination: str, time_key: str) -> float:
        """Fast lookup avoiding repeated timestamp parsing inside Monte Carlo loops."""

        if origin == destination:
            return 0.0
        value = self._cache.get((origin, destination, time_key))
        if value is not None:
            return value
        value = self._cache.get((origin, destination, "__global__"))
        if value is not None:
            return value
        cached_h = self._haversine_cache.get((origin, destination))
        if cached_h is not None:
            return cached_h
        origin_coord = self.coordinates.get(origin)
        destination_coord = self.coordinates.get(destination)
        if origin_coord and destination_coord:
            mins = _haversine_minutes(
                origin_coord[0],
                origin_coord[1],
                destination_coord[0],
                destination_coord[1],
                self.speed_kmph,
            )
            self._haversine_cache[(origin, destination)] = mins
            return mins
        return self.fallback_minutes

    def get_minutes(self, origin: str, destination: str, departure: pd.Timestamp) -> TravelTimeObservation:
        origin = str(origin)
        destination = str(destination)
        if origin == destination:
            return TravelTimeObservation(minutes=0.0, source="self")

        time_key = _time_key(departure, self.time_granularity)
        for candidate in ((origin, destination, time_key), (origin, destination, "__global__")):
            value = self._cache.get(candidate)
            if value is not None:
                return TravelTimeObservation(minutes=float(value), source="cache")
        if self.coordinates:
            origin_coord = self.coordinates.get(origin)
            destination_coord = self.coordinates.get(destination)
            if origin_coord and destination_coord:
                minutes = self._haversine_cache.get((origin, destination))
                if minutes is None:
                    minutes = _haversine_minutes(
                        origin_coord[0],
                        origin_coord[1],
                        destination_coord[0],
                        destination_coord[1],
                        self.speed_kmph,
                    )
                    self._haversine_cache[(origin, destination)] = minutes
                return TravelTimeObservation(minutes=minutes, source="haversine")
        return TravelTimeObservation(minutes=self.fallback_minutes, source="fallback")


class GoogleMapsTravelTimeProvider(CachedTravelTimeProvider):
    """Cached provider that queries Google Maps Distance Matrix on cache misses."""

    def __init__(
        self,
        api_key: str,
        cache_path: Optional[Path] = None,
        *,
        time_granularity: str = "15min",
        fallback_minutes: float = 15.0,
        coordinates: Optional[Mapping[str, Tuple[float, float]]] = None,
        speed_kmph: float = 17.0,
        mode: str = "bicycling",
    ) -> None:
        self.api_key = api_key
        self.cache_path = Path(cache_path) if cache_path else None
        self.mode = mode
        cache = pd.read_parquet(self.cache_path) if self.cache_path and self.cache_path.exists() else None
        super().__init__(
            cache=cache,
            time_granularity=time_granularity,
            fallback_minutes=fallback_minutes,
            coordinates=coordinates,
            speed_kmph=speed_kmph,
        )

    def get_minutes(self, origin: str, destination: str, departure: pd.Timestamp) -> TravelTimeObservation:
        base = super().get_minutes(origin, destination, departure)
        if base.source in {"cache", "self"}:
            return base
        origin_coord = self.coordinates.get(str(origin))
        dest_coord = self.coordinates.get(str(destination))
        if not origin_coord or not dest_coord:
            return base

        try:
            import requests
        except ImportError as exc:  # pragma: no cover - optional runtime dependency
            raise RuntimeError("requests is required for GoogleMapsTravelTimeProvider") from exc

        params = {
            "origins": f"{origin_coord[0]},{origin_coord[1]}",
            "destinations": f"{dest_coord[0]},{dest_coord[1]}",
            "mode": self.mode,
            "key": self.api_key,
        }
        response = requests.get(
            "https://maps.googleapis.com/maps/api/distancematrix/json",
            params=params,
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        rows = payload.get("rows", [])
        if not rows or not rows[0].get("elements"):
            return base
        element = rows[0]["elements"][0]
        if element.get("status") != "OK":
            return base
        seconds = element["duration"]["value"]
        minutes = max(float(seconds) / 60.0, 1.0)
        time_key = _time_key(departure, self.time_granularity)
        self._cache[(str(origin), str(destination), time_key)] = minutes
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.to_frame().to_parquet(self.cache_path, index=False)
        return TravelTimeObservation(minutes=minutes, source="google_maps")


def ensure_positive_duration(minutes: float) -> float:
    return max(float(minutes), 1.0)


def _haversine_minutes(lat1: float, lon1: float, lat2: float, lon2: float, speed_kmph: float) -> float:
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    km = r * c
    speed = max(speed_kmph, 1.0)
    return max((km / speed) * 60.0, 1.0)
