"""Stream raw GBFS and MAPS JSON snapshots from Git objects into Zstd Parquet.

Reads directly from ``git ls-tree`` + ``git cat-file --batch`` without checking out
``data/raw/`` to disk. Splits data into:

- ``main``:      2025-10-01 <= ts < 2026-02-01  (high-frequency snapshots)
- ``secondary``: 2026-02-01 <= ts < 2026-09-01  (lower-frequency; filter via max gap)
- dropped:       ts >= 2026-09-01               (too sparse for trip inference)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

MAIN_START = datetime(2025, 10, 1, tzinfo=timezone.utc)
SECONDARY_START = datetime(2026, 2, 1, tzinfo=timezone.utc)
DROP_START = datetime(2026, 9, 1, tzinfo=timezone.utc)

STATION_STATUS_SCHEMA = pa.schema(
    [
        ("snapshot_ts", pa.timestamp("us", tz="UTC")),
        ("station_id", pa.string()),
        ("num_bikes_available", pa.int16()),
        ("num_docks_available", pa.int16()),
        ("is_installed", pa.bool_()),
        ("is_renting", pa.bool_()),
        ("is_returning", pa.bool_()),
        ("last_reported", pa.timestamp("us", tz="UTC")),
        ("prev_snapshot_gap_seconds", pa.float32()),
    ]
)

FREE_BIKES_SCHEMA = pa.schema(
    [
        ("snapshot_ts", pa.timestamp("us", tz="UTC")),
        ("bike_id", pa.string()),
        ("station_id", pa.string()),
        ("lat", pa.float32()),
        ("lon", pa.float32()),
        ("vehicle_type_id", pa.string()),
        ("is_reserved", pa.bool_()),
        ("is_disabled", pa.bool_()),
    ]
)

MAPS_BIKES_SCHEMA = pa.schema(
    [
        ("snapshot_ts", pa.timestamp("us", tz="UTC")),
        ("bike_id", pa.string()),
        ("station_id", pa.string()),
        ("lat", pa.float32()),
        ("lon", pa.float32()),
        ("vehicle_type_id", pa.string()),
        ("state", pa.string()),
    ]
)

STATION_INFO_SCHEMA = pa.schema(
    [
        ("station_id", pa.string()),
        ("name", pa.string()),
        ("lat", pa.float64()),
        ("lon", pa.float64()),
        ("capacity", pa.int32()),
        ("first_seen_at", pa.timestamp("us", tz="UTC")),
        ("last_seen_at", pa.timestamp("us", tz="UTC")),
    ]
)

SNAPSHOT_INDEX_SCHEMA = pa.schema(
    [
        ("source", pa.string()),
        ("tier", pa.string()),
        ("month", pa.string()),
        ("timestamp", pa.timestamp("us", tz="UTC")),
        ("prev_snapshot_gap_seconds", pa.float32()),
        ("next_snapshot_gap_seconds", pa.float32()),
        ("record_count", pa.int32()),
    ]
)


def parse_timestamp(label: str) -> Optional[datetime]:
    """Parse an ISO-8601 folder name into a UTC datetime, or None if invalid."""
    try:
        dt = datetime.fromisoformat(label)
    except ValueError:
        if label.endswith("Z"):
            try:
                dt = datetime.fromisoformat(label[:-1] + "+00:00")
            except ValueError:
                return None
        else:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def classify_tier(ts: datetime) -> Optional[str]:
    """Return 'main', 'secondary', or None (dropped) for a snapshot timestamp."""
    if MAIN_START <= ts < SECONDARY_START:
        return "main"
    if SECONDARY_START <= ts < DROP_START:
        return "secondary"
    return None


def list_raw_blobs(
    ref: str,
) -> Tuple[Dict[datetime, Dict[str, str]], Dict[datetime, str], Dict[str, int]]:
    """List raw GBFS and MAPS blob SHAs from Git without checking out files."""
    cmd = ["git", "ls-tree", "-r", "--full-tree", ref, "data/raw"]
    output = subprocess.check_output(cmd)
    gbfs: Dict[datetime, Dict[str, str]] = defaultdict(dict)
    maps: Dict[datetime, str] = {}
    stats = {
        "dropped_gbfs_folders": 0,
        "dropped_maps_folders": 0,
        "ignored_entries": 0,
    }
    dropped_gbfs: set[str] = set()
    dropped_maps: set[str] = set()

    for raw_line in output.splitlines():
        line = raw_line.decode("utf-8", errors="replace")
        try:
            meta, path = line.split("\t", 1)
        except ValueError:
            continue
        parts = meta.split()
        if len(parts) < 3 or parts[1] != "blob":
            continue
        sha = parts[2]

        segments = path.split("/")
        # Expected: data/raw/{GBFS|MAPS}/{timestamp}/{filename}.json
        if len(segments) != 5 or segments[0] != "data" or segments[1] != "raw":
            stats["ignored_entries"] += 1
            continue
        feed, folder, filename = segments[2], segments[3], segments[4]
        if not filename.endswith(".json"):
            stats["ignored_entries"] += 1
            continue
        ts = parse_timestamp(folder)
        if ts is None:
            stats["ignored_entries"] += 1
            continue
        tier = classify_tier(ts)
        if tier is None:
            if feed == "GBFS":
                dropped_gbfs.add(folder)
            elif feed == "MAPS":
                dropped_maps.add(folder)
            continue

        if feed == "GBFS":
            if filename in {
                "station_information.json",
                "station_status.json",
                "free_bike_status.json",
            }:
                gbfs[ts][filename] = sha
        elif feed == "MAPS" and filename == "nextbike_live.json":
            maps[ts] = sha

    stats["dropped_gbfs_folders"] = len(dropped_gbfs)
    stats["dropped_maps_folders"] = len(dropped_maps)
    return gbfs, maps, stats


def compute_gaps(
    timestamps: List[datetime],
) -> Dict[datetime, Tuple[Optional[float], Optional[float]]]:
    """Compute (prev_gap_seconds, next_gap_seconds) for sorted UTC timestamps."""
    gaps: Dict[datetime, Tuple[Optional[float], Optional[float]]] = {}
    n = len(timestamps)
    for i, ts in enumerate(timestamps):
        prev_gap = (ts - timestamps[i - 1]).total_seconds() if i > 0 else None
        next_gap = (timestamps[i + 1] - ts).total_seconds() if i < n - 1 else None
        gaps[ts] = (prev_gap, next_gap)
    return gaps


class GitBatchReader:
    """Persistent ``git cat-file --batch`` reader for fast streaming blob reads."""

    def __init__(self) -> None:
        self._proc = subprocess.Popen(
            ["git", "cat-file", "--batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=1024 * 1024,
        )

    def read_blob(self, sha: str) -> bytes:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(f"{sha}\n".encode("ascii"))
        self._proc.stdin.flush()
        header = self._proc.stdout.readline().decode("ascii").strip()
        parts = header.split()
        if len(parts) < 3 or parts[1] != "blob":
            raise RuntimeError(f"Unexpected git cat-file header for {sha}: {header!r}")
        size = int(parts[2])
        data = self._proc.stdout.read(size)
        if len(data) != size:
            raise RuntimeError(f"Short read for {sha}: expected {size}, got {len(data)}")
        # Consume trailing newline added by git cat-file --batch
        nl = self._proc.stdout.read(1)
        if nl not in (b"\n", b""):
            raise RuntimeError(f"Missing trailing newline for {sha}: {nl!r}")
        return data

    def close(self) -> None:
        if self._proc.stdin is not None:
            self._proc.stdin.close()
        self._proc.wait(timeout=30)

    def __enter__(self) -> "GitBatchReader":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _safe_int(value: object, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: object) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_str(value: object) -> Optional[str]:
    if value is None:
        return None
    return str(value)


def _safe_bool(value: object, default: bool = False) -> bool:
    if value is None:
        return default
    return bool(value)


def _parse_epoch_seconds(value: object) -> Optional[datetime]:
    if value is None:
        return None
    try:
        sec = float(value)
        if sec <= 0:
            return None
        return datetime.fromtimestamp(sec, tz=timezone.utc)
    except (TypeError, ValueError, OSError):
        return None


def _write_table(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd", compression_level=6)


def _group_by_month(timestamps: Iterable[datetime]) -> Dict[Tuple[str, str], List[datetime]]:
    grouped: Dict[Tuple[str, str], List[datetime]] = defaultdict(list)
    for ts in sorted(timestamps):
        tier = classify_tier(ts)
        if tier is None:
            continue
        month = ts.strftime("%Y-%m")
        grouped[(tier, month)].append(ts)
    return dict(sorted(grouped.items()))


def process_gbfs(
    reader: GitBatchReader,
    gbfs: Dict[datetime, Dict[str, str]],
    output_dir: Path,
) -> Tuple[List[dict], Dict[tuple, Tuple[datetime, datetime]], dict]:
    """Process all GBFS snapshots month-by-month into Zstd Parquet files."""
    sorted_ts = sorted(gbfs.keys())
    gaps = compute_gaps(sorted_ts)
    by_month = _group_by_month(sorted_ts)

    index_rows: List[dict] = []
    # Deduplicate station metadata: (station_id, name, lat, lon, capacity) -> (first_seen, last_seen)
    station_history: Dict[tuple, List[datetime]] = {}
    summary = {
        "gbfs_snapshots": len(sorted_ts),
        "gbfs_status_rows": 0,
        "gbfs_free_bike_rows": 0,
        "gbfs_free_bikes_with_station_id": 0,
        "gbfs_parse_errors": 0,
    }

    for (tier, month), ts_list in by_month.items():
        t0 = time.monotonic()
        st_cols: Dict[str, list] = defaultdict(list)
        fb_cols: Dict[str, list] = defaultdict(list)

        for ts in ts_list:
            files = gbfs[ts]
            prev_gap, next_gap = gaps[ts]

            # 1) station_information.json (deduplicated)
            si_sha = files.get("station_information.json")
            if si_sha:
                try:
                    payload = json.loads(reader.read_blob(si_sha))
                    for st in payload.get("data", {}).get("stations", []):
                        station_id = _safe_str(st.get("station_id"))
                        if not station_id:
                            continue
                        name = _safe_str(st.get("name"))
                        lat = _safe_float(st.get("lat"))
                        lon = _safe_float(st.get("lon"))
                        cap_raw = st.get("capacity")
                        if cap_raw is None:
                            cap_raw = st.get("vehicle_capacity")
                        if cap_raw is None:
                            cap_raw = st.get("docks")
                        capacity = _safe_int(cap_raw, 0)
                        key = (station_id, name, lat, lon, capacity)
                        if key not in station_history:
                            station_history[key] = [ts, ts]
                        else:
                            station_history[key][1] = ts
                except Exception as exc:
                    if summary["gbfs_parse_errors"] < 5:
                        print(f"[GBFS] parse error (station_information) at {ts}: {exc}", flush=True)
                    summary["gbfs_parse_errors"] += 1

            # 2) station_status.json
            ss_sha = files.get("station_status.json")
            ss_count = 0
            if ss_sha:
                try:
                    payload = json.loads(reader.read_blob(ss_sha))
                    for st in payload.get("data", {}).get("stations", []):
                        station_id = _safe_str(st.get("station_id"))
                        if not station_id:
                            continue
                        st_cols["snapshot_ts"].append(ts)
                        st_cols["station_id"].append(station_id)
                        st_cols["num_bikes_available"].append(_safe_int(st.get("num_bikes_available"), 0))
                        st_cols["num_docks_available"].append(_safe_int(st.get("num_docks_available"), 0))
                        st_cols["is_installed"].append(_safe_bool(st.get("is_installed"), True))
                        st_cols["is_renting"].append(_safe_bool(st.get("is_renting"), True))
                        st_cols["is_returning"].append(_safe_bool(st.get("is_returning"), True))
                        st_cols["last_reported"].append(_parse_epoch_seconds(st.get("last_reported")))
                        st_cols["prev_snapshot_gap_seconds"].append(prev_gap)
                        ss_count += 1
                except Exception as exc:
                    if summary["gbfs_parse_errors"] < 5:
                        print(f"[GBFS] parse error (station_status) at {ts}: {exc}", flush=True)
                    summary["gbfs_parse_errors"] += 1

            # 3) free_bike_status.json
            fb_sha = files.get("free_bike_status.json")
            fb_count = 0
            if fb_sha:
                try:
                    payload = json.loads(reader.read_blob(fb_sha))
                    for b in payload.get("data", {}).get("bikes", []):
                        bike_id = _safe_str(b.get("bike_id"))
                        if not bike_id:
                            continue
                        station_id = _safe_str(b.get("station_id"))
                        if station_id is not None:
                            summary["gbfs_free_bikes_with_station_id"] += 1
                        fb_cols["snapshot_ts"].append(ts)
                        fb_cols["bike_id"].append(bike_id)
                        fb_cols["station_id"].append(station_id)
                        fb_cols["lat"].append(_safe_float(b.get("lat")))
                        fb_cols["lon"].append(_safe_float(b.get("lon")))
                        fb_cols["vehicle_type_id"].append(_safe_str(b.get("vehicle_type_id")))
                        fb_cols["is_reserved"].append(_safe_bool(b.get("is_reserved"), False))
                        fb_cols["is_disabled"].append(_safe_bool(b.get("is_disabled"), False))
                        fb_count += 1
                except Exception as exc:
                    if summary["gbfs_parse_errors"] < 5:
                        print(f"[GBFS] parse error (free_bike_status) at {ts}: {exc}", flush=True)
                    summary["gbfs_parse_errors"] += 1

            index_rows.append(
                {
                    "source": "gbfs",
                    "tier": tier,
                    "month": month,
                    "timestamp": ts,
                    "prev_snapshot_gap_seconds": prev_gap,
                    "next_snapshot_gap_seconds": next_gap,
                    "record_count": fb_count if fb_sha else ss_count,
                }
            )

        if st_cols["snapshot_ts"]:
            st_table = pa.table(st_cols, schema=STATION_STATUS_SCHEMA)
            _write_table(st_table, output_dir / "gbfs_station_status" / tier / f"{month}.parquet")
            summary["gbfs_status_rows"] += st_table.num_rows
        if fb_cols["snapshot_ts"]:
            fb_table = pa.table(fb_cols, schema=FREE_BIKES_SCHEMA)
            _write_table(fb_table, output_dir / "gbfs_free_bikes" / tier / f"{month}.parquet")
            summary["gbfs_free_bike_rows"] += fb_table.num_rows

        elapsed = time.monotonic() - t0
        print(
            f"[GBFS] {tier}/{month}: {len(ts_list)} snaps, "
            f"{len(st_cols['snapshot_ts'])} status rows, "
            f"{len(fb_cols['snapshot_ts'])} free_bike rows ({elapsed:.1f}s)",
            flush=True,
        )

    return index_rows, {k: (v[0], v[1]) for k, v in station_history.items()}, summary


def process_maps(
    reader: GitBatchReader,
    maps: Dict[datetime, str],
    output_dir: Path,
) -> Tuple[List[dict], dict]:
    """Process all MAPS snapshots month-by-month into Zstd Parquet files."""
    sorted_ts = sorted(maps.keys())
    gaps = compute_gaps(sorted_ts)
    by_month = _group_by_month(sorted_ts)

    index_rows: List[dict] = []
    summary = {
        "maps_snapshots": len(sorted_ts),
        "maps_bike_rows": 0,
        "maps_parse_errors": 0,
    }

    for (tier, month), ts_list in by_month.items():
        t0 = time.monotonic()
        cols: Dict[str, list] = defaultdict(list)

        for ts in ts_list:
            sha = maps[ts]
            prev_gap, next_gap = gaps[ts]
            rec_count = 0
            try:
                payload = json.loads(reader.read_blob(sha))
                for country in payload.get("countries", []):
                    for city in country.get("cities", []):
                        for place in city.get("places", []):
                            station_uid = place.get("uid") or place.get("id")
                            if station_uid is None:
                                continue
                            station_id = str(station_uid)
                            lat = _safe_float(place.get("lat"))
                            lon = _safe_float(place.get("lng"))
                            bike_list = place.get("bike_list") or []
                            bike_numbers = place.get("bike_numbers")

                            extracted: List[Tuple[str, str, Optional[str]]] = []
                            for bike in bike_list:
                                number = bike.get("number") or bike.get("num") or bike.get("bike_number")
                                if number is None:
                                    continue
                                state = str(bike.get("state") or "free").lower()
                                vtype = _safe_str(bike.get("bike_type"))
                                extracted.append((str(number), state, vtype))

                            if not extracted and bike_numbers:
                                if isinstance(bike_numbers, str):
                                    numbers = [item.strip() for item in bike_numbers.split(",") if item.strip()]
                                elif isinstance(bike_numbers, list):
                                    numbers = [str(item) for item in bike_numbers if item]
                                else:
                                    numbers = []
                                vtype_fallback = _safe_str(place.get("bike_types"))
                                for num in numbers:
                                    extracted.append((num, "free", vtype_fallback))

                            for bike_id, state, vtype in extracted:
                                cols["snapshot_ts"].append(ts)
                                cols["bike_id"].append(bike_id)
                                cols["station_id"].append(station_id)
                                cols["lat"].append(lat)
                                cols["lon"].append(lon)
                                cols["vehicle_type_id"].append(vtype)
                                cols["state"].append(state)
                                rec_count += 1
            except Exception as exc:
                if summary["maps_parse_errors"] < 5:
                    print(f"[MAPS] parse error at {ts}: {exc}", flush=True)
                summary["maps_parse_errors"] += 1

            index_rows.append(
                {
                    "source": "maps",
                    "tier": tier,
                    "month": month,
                    "timestamp": ts,
                    "prev_snapshot_gap_seconds": prev_gap,
                    "next_snapshot_gap_seconds": next_gap,
                    "record_count": rec_count,
                }
            )

        if cols["snapshot_ts"]:
            table = pa.table(cols, schema=MAPS_BIKES_SCHEMA)
            _write_table(table, output_dir / "maps_bikes" / tier / f"{month}.parquet")
            summary["maps_bike_rows"] += table.num_rows

        elapsed = time.monotonic() - t0
        print(
            f"[MAPS] {tier}/{month}: {len(ts_list)} snaps, "
            f"{len(cols['snapshot_ts'])} bike rows ({elapsed:.1f}s)",
            flush=True,
        )

    return index_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compact Git-tracked raw JSON snapshots to Parquet.")
    parser.add_argument("--ref", default="HEAD", help="Git ref containing data/raw/ (default: HEAD).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/parquet"),
        help="Destination directory for Parquet store (default: data/parquet).",
    )
    args = parser.parse_args()

    t_start = time.monotonic()
    print(f"Listing raw blobs from git ref {args.ref}...", flush=True)
    gbfs, maps, list_stats = list_raw_blobs(args.ref)
    print(
        f"Found {len(gbfs)} GBFS and {len(maps)} MAPS kept snapshots "
        f"(dropped {list_stats['dropped_gbfs_folders']} GBFS / "
        f"{list_stats['dropped_maps_folders']} MAPS folders >= 2026-09-01, "
        f"ignored {list_stats['ignored_entries']} non-snapshot entries).",
        flush=True,
    )

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    with GitBatchReader() as reader:
        gbfs_index, station_history, gbfs_summary = process_gbfs(reader, gbfs, output_dir)
        maps_index, maps_summary = process_maps(reader, maps, output_dir)

    # Write deduplicated station_information.parquet
    si_rows = sorted(
        [
            {
                "station_id": key[0],
                "name": key[1],
                "lat": key[2],
                "lon": key[3],
                "capacity": key[4],
                "first_seen_at": span[0],
                "last_seen_at": span[1],
            }
            for key, span in station_history.items()
        ],
        key=lambda r: (r["station_id"], r["first_seen_at"]),
    )
    si_table = pa.Table.from_pylist(si_rows, schema=STATION_INFO_SCHEMA)
    _write_table(si_table, output_dir / "station_information.parquet")

    # Write snapshots_index.parquet
    all_index = sorted(gbfs_index + maps_index, key=lambda r: (r["source"], r["timestamp"]))
    idx_table = pa.Table.from_pylist(all_index, schema=SNAPSHOT_INDEX_SCHEMA)
    _write_table(idx_table, output_dir / "snapshots_index.parquet")

    total_elapsed = time.monotonic() - t_start
    print("\n=== Compaction Summary ===", flush=True)
    print(f"Elapsed: {total_elapsed:.1f}s", flush=True)
    print(f"station_information rows (deduped): {si_table.num_rows}", flush=True)
    print(f"snapshots_index rows: {idx_table.num_rows}", flush=True)
    for k, v in {**list_stats, **gbfs_summary, **maps_summary}.items():
        print(f"  {k}: {v}", flush=True)


if __name__ == "__main__":
    main()
