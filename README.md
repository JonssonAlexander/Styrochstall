# Styr & Ställ Analysis and Simulation

This repository provides an end-to-end workflow to analyze Gothenburg's bike share (Styr & Ställ / Nextbike) using GBFS feeds, calibrate demand and travel models, and evaluate rental-time policies via discrete-event simulation.

## Project structure

```text
├── configs/                 # Calibration and simulation YAML configs
├── data/                    # External boundaries, local parquet store, processed tables, models
├── docs/                    # Project notes and lab report
├── notebooks/               # Exploratory and policy evaluation notebooks
├── reports/
│   ├── figures/             # Static PNG/GIF figures
│   ├── maps/                # Interactive HTML maps
│   └── summaries/           # Generated markdown diagnostics
├── scripts/
│   ├── data/                # Snapshot ingestion, compaction, caches, sim prep
│   ├── analysis/            # Diagnostics, rebalancing, Markov, Monte Carlo
│   └── visualization/       # OD, activity, dependency, and stockout plots
├── src/styrstell/           # Installable Python package and CLI entry points
└── tests/                   # Unit and regression tests
```

## Getting started

1. Create a virtual environment with Python 3.11+ and install dependencies:
   ```bash
   pip install -e .[dev]
   ```
2. Configure the run parameters in `styrstell/config.py`, or provide an override YAML/JSON file when invoking the CLI.
3. Calibrate demand, travel-time, and OD models (cached to `data/models/`):
   ```bash
   styrstell-calibrate --config configs/calibration.yaml
   ```
4. Simulate rental policies and output KPIs and plots:
   ```bash
   styrstell-simulate --config configs/simulation.yaml
   ```

The notebooks in `notebooks/` demonstrate calibration diagnostics and policy comparisons using the cached artifacts. Station identifiers in the GBFS feed are carried through transparently; when a specific station ID is not required (e.g., in examples or tests), stable placeholders are used and the analysis does not depend on their specific values.

## Data management

- Compacted Zstd-compressed Parquet snapshots live locally under `data/parquet/` (gitignored; generated directly from Git history via `scripts/compact_git_raw_to_parquet.py` without checking out ~15 GB of raw JSONs):
  - `main` (`2025-10`–`2026-01`): high-frequency primary dataset (~70–112 snapshots/day).
  - `secondary` (`2026-02`–`2026-08`): lower-frequency secondary dataset; filter transitions using `--max-snapshot-gap-seconds` (e.g., `3600`).
  - `2026-09`–`2026-12`: dropped (too sparse for trip inference).
  - Tables: `snapshots_index.parquet`, `station_information.parquet` (deduplicated), `gbfs_station_status/{tier}/{YYYY-MM}.parquet`, `gbfs_free_bikes/{tier}/{YYYY-MM}.parquet`, and `maps_bikes/{tier}/{YYYY-MM}.parquet`.
- Normalized parquet tables live in `data/processed/`.
- Model parameters (λ, travel-time distributions, OD matrices) are serialized to `data/models/`.
- Derived dashboards and figures are written to `data/cache/` or `reports/`.

## Commands

- `styrstell-calibrate`: Read snapshots from `data/parquet/` with `--no-fetch --tier main|secondary` (or fetch fresh GBFS snapshots), build time series features, estimate λ, travel-time distributions, time-varying OD matrices, and an aggregate OD probability matrix for sampling workflows.
- `styrstell-simulate`: Load calibrated artifacts, run the SimPy-based environment across policy scenarios, and emit KPI tables and comparison plots.
- `styrstell-infer-trips --tier main|secondary [--max-snapshot-gap-seconds N]`: Reconstruct observed trips from GBFS `free_bike_status` data (Parquet store or raw JSON fallback) and store them in `data/processed/trips.parquet` (or `trips_secondary.parquet`).
- `styrstell-infer-maps-trips --tier main|secondary [--max-snapshot-gap-seconds N]`: Reconstruct observed trips from Nextbike MAPS bike lists (Parquet store or raw JSON fallback) and save them to `data/processed/maps_trips.parquet` (or `maps_trips_secondary.parquet`).
- `styrstell-observed-od`: Build observed edge lists, OD matrices (plus a row-normalised probability matrix), and travel-time distributions from the inferred trips for downstream exploration/visualisation.
- `python scripts/data/compact_git_raw_to_parquet.py`: Stream-compact Git-tracked raw JSON snapshots into the tiered Zstd Parquet store under `data/parquet/` without checking out `data/raw/`.
- `python scripts/data/populate_data.py`: Grab one or multiple GBFS/MAPS snapshots (via the public Nextbike endpoints).
- `python scripts/data/build_travel_time_cache.py` / `python scripts/data/update_travel_time_cache.py`: Build or update the station-to-station travel-time cache.
- `python scripts/data/prepare_simulation_data.py`: Prepare initial inventory, departures, and rebalancing inputs for Monte Carlo runs.
- `python scripts/analysis/analyze_data.py`: Generate a markdown/console summary of processed snapshots and calibrated models under `reports/summaries/`.
- `python scripts/analysis/compare_gbfs_maps.py`: Compare per-station bike counts between GBFS and MAPS, producing a parquet table, Plotly animation (`reports/maps/`), and optional GIF (`reports/figures/`).
- `python scripts/analysis/detect_rebalancing.py`: Flag potential rebalancing movements by pairing large station count drops and spikes.
- `python scripts/analysis/find_station_candidates.py`: Score candidate locations for new stations (combining out-of-station drop-off clusters, OD corridor flow across coverage gaps, and nearby stockout pressure) plus existing overflow expansion priorities, writing `reports/maps/station_candidates_map.html` and `reports/summaries/station_siting_report.md`.
- `python scripts/analysis/graph_diagnostics.py`: Analyse the observed OD graph for (near) absorbing stations and strongly connected components.
- `python scripts/analysis/build_markov_chain.py` / `simulate_markov_paths.py` / `run_monte_carlo_simulation.py` / `analyze_simulation_outputs.py`: Build Markov transitions and run/summarize Monte Carlo simulations.
- `python scripts/visualization/plot_od_graph.py`: Render estimated OD flows as a static geographic graph (`reports/figures/od_graph.png`).
- `python scripts/visualization/plot_od_map.py`: Build an interactive Leaflet OD flow map (`reports/maps/od_graph.html`).
- `python scripts/visualization/plot_station_activity_map.py`: Create a Folium map showing per-station trip activity.
- `python scripts/visualization/plot_station_status_timemap.py`: Create a time-animated station status map.
- `python scripts/visualization/plot_stockout_probability_map.py`: Visualize Monte Carlo stockout probabilities on a time-animated map.
- `python scripts/visualization/graph_components_map.py`: Visualise absorbing stations and strongly connected components on a Folium map.
- `python scripts/visualization/graph_dependency_map.py`: Visualise component equilibria and inflow dependencies on a Folium map.

Both CLI commands accept a `--config` flag pointing to a JSON/YAML file matching the typed configuration schema in `src/styrstell/config.py`.

## Reproducibility & performance

Pipelines favor parquet caching, incremental fetches, and pragmatic resampling (per-minute or five-minute). Processing steps withstand schema drift, missing GBFS fields, and backfill the minimal requirements (e.g., capacities inferred from historical maxima). Subsampling options keep calibration/simulation laptop-friendly.

## Development

- Run `pytest` to execute unit tests.
- Run `mypy styrstell` for type checking.
- Notebooks expect an active ipykernel in the same environment (`python -m ipykernel install --user --name styrstell`).

## License

MIT License.
