"""Shared Folium basemap helpers that work cleanly from local file:// HTML files."""
from __future__ import annotations

from typing import Sequence

import folium

ESRI_LIGHT_GRAY_BASE = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}"
)
ESRI_LIGHT_GRAY_LABELS = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}"
)


def create_base_map(
    location: Sequence[float],
    zoom_start: int = 12,
) -> folium.Map:
    """Create a Folium map using Esri World Light Gray Canvas (no API key or Referer required)."""

    fmap = folium.Map(location=list(location), zoom_start=zoom_start, tiles=None)
    folium.TileLayer(
        tiles=ESRI_LIGHT_GRAY_BASE,
        attr="Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ",
        name="Light Gray Canvas",
        control=True,
    ).add_to(fmap)
    folium.TileLayer(
        tiles=ESRI_LIGHT_GRAY_LABELS,
        attr="Tiles &copy; Esri",
        name="Place Labels",
        overlay=True,
        control=False,
    ).add_to(fmap)
    return fmap
