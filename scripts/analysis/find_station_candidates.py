"""Find and map recommended new Styr & Ställ stations and expansion candidates."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import folium
from folium.plugins import HeatMap
import numpy as np
import pandas as pd
import typer

from styrstell.analysis import SitingConfig, load_floating_observations, score_station_candidates
from styrstell.reporting import create_base_map
from styrstell.utils import ensure_directory

app = typer.Typer(add_completion=False)


def _render_map(
    stations: pd.DataFrame,
    floating: pd.DataFrame,
    candidates: pd.DataFrame,
    expansions: pd.DataFrame,
    edges: Optional[pd.DataFrame],
    boundary_path: Optional[Path],
    output_html: Path,
    top_k: int,
) -> None:
    center = [float(stations["lat"].mean()), float(stations["lon"].mean())]
    fmap = create_base_map(location=center, zoom_start=12)

    if boundary_path is not None and boundary_path.exists():
        import json

        geo = json.loads(boundary_path.read_text(encoding="utf-8"))
        folium.GeoJson(
            geo,
            name="Gothenburg boundary",
            style_function=lambda _: {"color": "#666666", "weight": 1.2, "fillOpacity": 0.0},
        ).add_to(fmap)

    # 1. Background OD corridors (subtle, off by default for clarity)
    if edges is not None and not edges.empty:
        corridor_layer = folium.FeatureGroup(name="Top 150 OD corridors", show=False)
        st_coords = {
            str(sid): (float(lat), float(lon))
            for sid, lat, lon in zip(stations["station_id"], stations["lat"], stations["lon"])
        }
        top_edges = edges.loc[edges["origin_station_id"] != edges["destination_station_id"]].nlargest(150, "trip_count")
        max_w = float(top_edges["trip_count"].max()) if not top_edges.empty else 1.0
        for orig, dest, w in zip(
            top_edges["origin_station_id"].astype(str),
            top_edges["destination_station_id"].astype(str),
            top_edges["trip_count"].astype(float),
        ):
            p0, p1 = st_coords.get(orig), st_coords.get(dest)
            if p0 and p1:
                folium.PolyLine(
                    locations=[p0, p1],
                    color="#3182bd",
                    weight=0.8 + 3.0 * (w / max_w),
                    opacity=0.35,
                ).add_to(corridor_layer)
        corridor_layer.add_to(fmap)

    # 2. Out-of-station drop-off heatmap (unique bikes per 100m cell)
    if not floating.empty:
        heat_layer = folium.FeatureGroup(name="Out-of-station drop-off heatmap", show=True)
        fl = floating.copy()
        fl["gx"] = np.round(fl["x"] / 100.0).astype(np.int64)
        fl["gy"] = np.round(fl["y"] / 100.0).astype(np.int64)
        heat_df = (
            fl.groupby(["gx", "gy"], as_index=False)
            .agg(lat=("lat", "median"), lon=("lon", "median"), weight=("bike_id", "nunique"))
        )
        heat_points = heat_df[["lat", "lon", "weight"]].values.tolist()
        HeatMap(
            heat_points,
            radius=16,
            blur=20,
            min_opacity=0.25,
            max_zoom=15,
            gradient={0.2: "#fee08b", 0.5: "#fc8d59", 0.85: "#d73027"},
        ).add_to(heat_layer)
        heat_layer.add_to(fmap)

    # 3. Existing 300m coverage buffers (toggleable, off by default)
    buf_layer = folium.FeatureGroup(name="Existing 300m coverage", show=False)
    for lat, lon in zip(stations["lat"], stations["lon"]):
        folium.Circle(
            location=[float(lat), float(lon)],
            radius=300,
            color="#4a5568",
            weight=0.5,
            fill=True,
            fill_color="#4a5568",
            fill_opacity=0.08,
        ).add_to(buf_layer)
    buf_layer.add_to(fmap)

    # 4. Existing stations
    st_layer = folium.FeatureGroup(name=f"Existing stations ({len(stations)})", show=True)
    for sid, name, lat, lon, cap in zip(
        stations["station_id"],
        stations["name"],
        stations["lat"],
        stations["lon"],
        stations["capacity"],
    ):
        folium.CircleMarker(
            location=[float(lat), float(lon)],
            radius=4,
            color="#2b6cb0",
            weight=1,
            fill=True,
            fill_color="#4299e1",
            fill_opacity=0.8,
            tooltip=f"{name} (cap {int(cap)})",
        ).add_to(st_layer)
    st_layer.add_to(fmap)

    # 5. Top 10 Existing Station Expansion / Overflow Candidates
    exp_top = expansions.head(10)
    exp_layer = folium.FeatureGroup(name="Top 10 expansion / overflow stations", show=True)
    for rank, row in enumerate(exp_top.itertuples(), start=1):
        popup_html = (
            f"<b>Expand #{rank}: {row.name}</b><br>"
            f"Expansion score: {row.expansion_score:.2f}<br>"
            f"Overflow bikes (&le;250m): {int(row.overflow_unique_bikes)}<br>"
            f"Peak stockout prob: {row.peak_stockout_prob:.1%}<br>"
            f"Total departures: {int(row.total_departures):,}<br>"
            f"Inferred capacity: {int(row.capacity)}"
        )
        folium.CircleMarker(
            location=[float(row.lat), float(row.lon)],
            radius=9,
            color="#d97706",
            weight=2.5,
            fill=True,
            fill_color="#fbbf24",
            fill_opacity=0.45,
            tooltip=f"Expand #{rank}: {row.name}",
            popup=folium.Popup(popup_html, max_width=280),
        ).add_to(exp_layer)
    exp_layer.add_to(fmap)

    # 6. Top K Recommended New Stations
    selected = candidates.loc[candidates["selected_rank"].notna()].sort_values("selected_rank").head(top_k)
    new_layer = folium.FeatureGroup(name=f"Top {len(selected)} recommended new stations", show=True)
    for row in selected.itertuples():
        r = int(row.selected_rank)
        gmaps_url = f"https://www.google.com/maps?q={row.lat:.6f},{row.lon:.6f}"
        popup_html = (
            f"<b>New Station Candidate #{r}</b><br>"
            f"<b>Need score:</b> {row.need_score:.3f}<br>"
            f"Floating unique bikes (200m): <b>{int(row.floating_unique_bikes)}</b> ({int(row.floating_unique_days)} days)<br>"
            f"Corridor trips passing (250m): <b>{int(round(row.corridor_flow)):,}</b><br>"
            f"Stockout pressure score: {row.stockout_score:.2f}<br>"
            f"Nearest station: {row.nearest_station_name} ({int(round(row.nearest_station_dist_m))} m)<br>"
            f"<a href='{gmaps_url}' target='_blank'>{row.lat:.5f}, {row.lon:.5f} (Google Maps)</a>"
        )
        folium.Circle(
            location=[float(row.lat), float(row.lon)],
            radius=300,
            color="#b91c1c",
            weight=1.2,
            dash_array="4 4",
            fill=True,
            fill_color="#ef4444",
            fill_opacity=0.10,
        ).add_to(new_layer)
        folium.Marker(
            location=[float(row.lat), float(row.lon)],
            tooltip=f"#{r} New station (score {row.need_score:.2f}, {int(row.floating_unique_bikes)} bikes)",
            popup=folium.Popup(popup_html, max_width=310),
            icon=folium.DivIcon(
                html=(
                    f"<div style='background:#dc2626;color:#fff;border:2px solid #fff;"
                    f"border-radius:50%;width:24px;height:24px;line-height:20px;"
                    f"text-align:center;font-weight:700;font-size:11px;"
                    f"box-shadow:0 1px 4px rgba(0,0,0,0.45);'>{r}</div>"
                ),
                icon_size=(24, 24),
                icon_anchor=(12, 12),
            ),
        ).add_to(new_layer)
    new_layer.add_to(fmap)

    folium.LayerControl(collapsed=False).add_to(fmap)

    legend_html = """
    <div style="position:fixed;bottom:24px;left:24px;z-index:9999;background:rgba(255,255,255,0.93);
                padding:10px 14px;border-radius:8px;border:1px solid #ccc;font-family:sans-serif;
                font-size:12px;line-height:1.6;box-shadow:0 2px 6px rgba(0,0,0,0.18);">
      <b>Station Siting Map</b><br>
      <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#dc2626;margin-right:6px;"></span>
      #1–#15 Recommended new station (300m catchment)<br>
      <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#fbbf24;border:2px solid #d97706;margin-right:6px;"></span>
      Top 10 expansion / overflow stations<br>
      <span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#4299e1;margin-right:6px;"></span>
      Existing Styr &amp; St&auml;ll station<br>
      <span style="display:inline-block;width:12px;height:8px;background:linear-gradient(90deg,#fee08b,#d73027);margin-right:6px;"></span>
      Out-of-station drop-off density (unique bikes)
    </div>
    """
    fmap.get_root().html.add_child(folium.Element(legend_html))

    ensure_directory(output_html.parent)
    fmap.save(str(output_html))


def _write_summary(
    candidates: pd.DataFrame,
    expansions: pd.DataFrame,
    floating_count: int,
    unique_floating_bikes: int,
    output_md: Path,
    top_k: int,
) -> None:
    selected = candidates.loc[candidates["selected_rank"].notna()].sort_values("selected_rank").head(top_k)
    lines = [
        "# Styr & Ställ Station Siting Report",
        "",
        "Combines three signals across **Oct 2025 – Aug 2026** (excluding Mölndal depot at Flöjelbergsgatan 7 B):",
        "",
        f"1. **Out-of-station drop-offs (weight 0.45):** {floating_count:,} deduplicated `(bike, 50m cell, day)` observations from **{unique_floating_bikes:,} unique bikes** within 200 m of each candidate.",
        "2. **OD corridor flow across gaps (weight 0.35):** Total station-to-station trips (`main`, 176k rides) whose straight-line corridor passes within 250 m (skipping 200 m around existing endpoints).",
        "3. **Nearby peak stockout pressure (weight 0.20):** Inverse-distance-weighted peak `demand_only` stockout probability from existing stations within 300–900 m.",
        "",
        "Minimum spacing: **250 m** from existing stations and **350 m** between recommended candidates.",
        "",
        f"## Top {len(selected)} Recommended New Stations",
        "",
        "| Rank | Lat | Lon | Score | Unique Bikes (200m) | Days | Corridor Flow (250m) | Stockout Score | Nearest Station | Dist (m) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|:---|---:|",
    ]
    for row in selected.itertuples():
        lines.append(
            f"| {int(row.selected_rank)} | {row.lat:.5f} | {row.lon:.5f} | {row.need_score:.3f} | "
            f"{int(row.floating_unique_bikes)} | {int(row.floating_unique_days)} | "
            f"{int(round(row.corridor_flow)):,} | {row.stockout_score:.2f} | "
            f"{row.nearest_station_name} | {int(round(row.nearest_station_dist_m))} |"
        )

    lines.extend(
        [
            "",
            "## Top 10 Existing Stations for Expansion / Overflow Docks",
            "",
            "| Rank | Station | Score | Overflow Bikes (≤250m) | Peak Stockout Prob | Departures | Inferred Cap |",
            "|---:|:---|---:|---:|---:|---:|---:|",
        ]
    )
    for rank, row in enumerate(expansions.head(10).itertuples(), start=1):
        lines.append(
            f"| {rank} | {row.name} | {row.expansion_score:.3f} | {int(row.overflow_unique_bikes)} | "
            f"{row.peak_stockout_prob:.1%} | {int(row.total_departures):,} | {int(row.capacity)} |"
        )

    lines.extend(
        [
            "",
            "> **Caveat:** Corridor flow currently uses straight-line station-to-station segments rather than routed cycling paths, so verify exact placement on the map (e.g. avoid Göta älv water, highways, or private land). Next upgrade: plug top candidates into OSRM street routing and re-run `run_monte_carlo_simulation.py`.",
            "",
        ]
    )
    ensure_directory(output_md.parent)
    output_md.write_text("\n".join(lines), encoding="utf-8")


@app.command()
def run(
    parquet_dir: Path = typer.Option(Path("data/parquet"), "--parquet-dir"),
    station_info_path: Path = typer.Option(Path("data/processed/station_information.parquet"), "--station-info"),
    edges_path: Path = typer.Option(Path("data/processed/observed_edge_list.parquet"), "--edges"),
    stockout_path: Path = typer.Option(Path("data/processed/monte_carlo_stockout_probabilities.parquet"), "--stockout-probs"),
    downtime_path: Path = typer.Option(Path("data/processed/monte_carlo_downtime.parquet"), "--downtime"),
    boundary_path: Optional[Path] = typer.Option(Path("data/external/gothenburg_boundary.geojson"), "--boundary"),
    top_k: int = typer.Option(15, "--top-k"),
    min_existing_dist_m: float = typer.Option(250.0, "--min-existing-dist-m"),
    min_candidate_spacing_m: float = typer.Option(350.0, "--min-candidate-spacing-m"),
    candidates_output: Path = typer.Option(Path("data/processed/station_candidates.parquet"), "--candidates-output"),
    expansions_output: Path = typer.Option(Path("data/processed/station_expansion_candidates.parquet"), "--expansions-output"),
    map_output: Path = typer.Option(Path("reports/maps/station_candidates_map.html"), "--output-map"),
    report_output: Path = typer.Option(Path("reports/summaries/station_siting_report.md"), "--output-report"),
) -> None:
    """Rank candidate new bike-share stations and existing overflow expansions."""

    stations = pd.read_parquet(station_info_path)
    stations["station_id"] = stations["station_id"].astype(str)
    stations["name"] = stations["name"].fillna(stations["station_id"]).astype(str)

    typer.echo("Loading out-of-station floating bike observations (main + secondary)...")
    floating = load_floating_observations(parquet_dir, stations["station_id"])
    typer.echo(
        f"Loaded {len(floating):,} deduplicated drop-offs from {floating['bike_id'].nunique():,} unique bikes."
    )

    edges = pd.read_parquet(edges_path) if edges_path.exists() else None
    stockout = pd.read_parquet(stockout_path) if stockout_path.exists() else None
    downtime = pd.read_parquet(downtime_path) if downtime_path.exists() else None

    cfg = SitingConfig(
        top_k=top_k,
        min_existing_dist_m=min_existing_dist_m,
        min_candidate_spacing_m=min_candidate_spacing_m,
    )
    typer.echo("Scoring candidate grid and existing station expansions...")
    candidates, expansions = score_station_candidates(
        stations=stations,
        floating=floating,
        edges=edges,
        stockout_probs=stockout,
        downtime=downtime,
        config=cfg,
    )

    ensure_directory(candidates_output.parent)
    candidates.drop(columns=["x", "y"]).to_parquet(candidates_output, index=False, compression="zstd")
    expansions.to_parquet(expansions_output, index=False, compression="zstd")

    _write_summary(
        candidates=candidates,
        expansions=expansions,
        floating_count=len(floating),
        unique_floating_bikes=int(floating["bike_id"].nunique()) if not floating.empty else 0,
        output_md=report_output,
        top_k=top_k,
    )
    _render_map(
        stations=stations,
        floating=floating,
        candidates=candidates,
        expansions=expansions,
        edges=edges,
        boundary_path=boundary_path,
        output_html=map_output,
        top_k=top_k,
    )
    selected = candidates.loc[candidates["selected_rank"].notna()].sort_values("selected_rank")
    typer.echo(f"Scored {len(candidates):,} candidate cells; selected top {len(selected)} new stations.")
    typer.echo(f"Report: {report_output}")
    typer.echo(f"Map:    {map_output}")


if __name__ == "__main__":
    app()
