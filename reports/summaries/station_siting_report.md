# Styr & Ställ Station Siting Report

Combines three signals across **Oct 2025 – Aug 2026** (excluding Mölndal depot at Flöjelbergsgatan 7 B):

1. **Out-of-station drop-offs (weight 0.45):** 22,751 deduplicated `(bike, 50m cell, day)` observations from **1,790 unique bikes** within 200 m of each candidate.
2. **OD corridor flow across gaps (weight 0.35):** Total station-to-station trips (`main`, 176k rides) whose straight-line corridor passes within 250 m (skipping 200 m around existing endpoints).
3. **Nearby peak stockout pressure (weight 0.20):** Inverse-distance-weighted peak `demand_only` stockout probability from existing stations within 300–900 m.

Minimum spacing: **250 m** from existing stations and **350 m** between recommended candidates.

## Top 15 Recommended New Stations

| Rank | Lat | Lon | Score | Unique Bikes (200m) | Days | Corridor Flow (250m) | Stockout Score | Nearest Station | Dist (m) |
|---:|---:|---:|---:|---:|---:|---:|---:|:---|---:|
| 1 | 57.69503 | 11.97669 | 0.891 | 40 | 75 | 17,653 | 0.94 | Kapellplatsen | 306 |
| 2 | 57.68829 | 11.98427 | 0.888 | 47 | 58 | 9,650 | 0.95 | Chalmers tvärgata (A) | 309 |
| 3 | 57.70582 | 11.97417 | 0.859 | 92 | 114 | 17,778 | 0.39 | Drottningtorget (A) | 266 |
| 4 | 57.70043 | 11.98174 | 0.830 | 55 | 67 | 14,415 | 0.52 | Bergakungen | 272 |
| 5 | 57.69503 | 11.95397 | 0.820 | 58 | 83 | 9,410 | 0.52 | Hagabion | 261 |
| 6 | 57.68829 | 11.97669 | 0.810 | 17 | 24 | 11,339 | 1.00 | Chalmers tvärgata (A) | 262 |
| 7 | 57.70043 | 11.94892 | 0.806 | 74 | 98 | 11,035 | 0.31 | Olof Palmes Plats (A) | 274 |
| 8 | 57.68829 | 11.99184 | 0.791 | 37 | 47 | 7,031 | 0.64 | Utlandagatan/Eklandagatan | 300 |
| 9 | 57.69503 | 11.96659 | 0.791 | 17 | 28 | 15,847 | 0.85 | Föreningsgatan | 291 |
| 10 | 57.69503 | 11.98932 | 0.786 | 46 | 65 | 8,595 | 0.47 | Renströmsgatan | 254 |
| 11 | 57.67884 | 12.00446 | 0.738 | 80 | 90 | 3,280 | 0.15 | Mejerigatan | 333 |
| 12 | 57.70987 | 11.99184 | 0.731 | 53 | 77 | 6,381 | 0.19 | Gårda Vesta | 278 |
| 13 | 57.68289 | 11.98679 | 0.712 | 16 | 24 | 5,142 | 0.68 | Mossen | 251 |
| 14 | 57.69233 | 11.94892 | 0.706 | 40 | 54 | 3,244 | 0.31 | Linnéplatsen (A) | 287 |
| 15 | 57.70043 | 11.93883 | 0.693 | 34 | 58 | 5,526 | 0.23 | Masthuggstorget | 304 |

## Top 10 Existing Stations for Expansion / Overflow Docks

| Rank | Station | Score | Overflow Bikes (≤250m) | Peak Stockout Prob | Departures | Inferred Cap |
|---:|:---|---:|---:|---:|---:|---:|
| 1 | Landala torg | 0.752 | 87 | 61.0% | 2,196 | 22 |
| 2 | Kastellgatan | 0.751 | 113 | 54.5% | 2,372 | 28 |
| 3 | Utlandagatan/Eklandagatan | 0.746 | 41 | 75.0% | 2,544 | 22 |
| 4 | Gibraltargatan/Eklandagatan | 0.739 | 30 | 79.0% | 2,948 | 23 |
| 5 | Valand (A) | 0.732 | 194 | 37.5% | 2,127 | 23 |
| 6 | Föreningsgatan | 0.710 | 85 | 51.0% | 1,785 | 25 |
| 7 | Olof Palmes Plats (A) | 0.703 | 294 | 16.5% | 3,566 | 42 |
| 8 | Chalmers tvärgata (A) | 0.703 | 19 | 76.0% | 4,325 | 27 |
| 9 | Stigbergstorget | 0.697 | 62 | 53.0% | 2,184 | 25 |
| 10 | Kapellplatsen | 0.680 | 86 | 42.0% | 1,876 | 26 |

> **Caveat:** Corridor flow currently uses straight-line station-to-station segments rather than routed cycling paths, so verify exact placement on the map (e.g. avoid Göta älv water, highways, or private land). Next upgrade: plug top candidates into OSRM street routing and re-run `run_monte_carlo_simulation.py`.
