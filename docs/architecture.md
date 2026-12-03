# Architecture & Design Invariants

`legwork` is intentionally split into small, race-agnostic pure-computation modules (`legwork_ultra/`) with explicit boundaries:

## Pipeline

1. **Geometry (`route.py`, `climbs.py`):**
   - `Route.from_gpx` parses GPX 1.1, GPX 1.0, and namespace-less `<trkpt>` tracks, drops duplicate sub-centimetre steps, and smooths elevation with a distance-scaled moving average (~35 m span on dense tracks, bypassed on sparse ≥25 m tracks).
   - **Invariant:** Any calculation non-linear in gradient (such as Tobler's exponential hiking function) MUST run on `Route.resample(100.0)` rather than raw GPS points, where short steps create extreme gradient spikes.
   - `climbs.find_climbs` uses hysteresis pivot detection (default 150 m min gain, 25 m noise slack).

2. **Pacing & Solar (`pacing.py`, `solar.py`):**
   - `build_plan` calibrates a single scalar on top of the Jones–Ross triple (`11 km/h` flat, `900 m/h` up, `1,800 m/h` down) so total moving time equals `target_hours`, applies the linear `FatigueCurve` identically to Jones–Ross and the Tobler comparison line, and partitions the course into exact 1-hour terrain segments.
   - `solar.py` implements NOAA solar zenith crossings (`90.833°` official, `96.0°` civil twilight) for any latitude, longitude, and UTC offset, including polar day/night (`None` sunrise/sunset).

3. **Aid Stations & Fuelling (`aidstations.py`, `grid.py`, `nutrition.py`, `checkpoint.py`):**
   - Food legs are cut between stations offering `Food`. Drop bags (`--drop-bags`) are opt-in; carrying all food from km 0 is the default.
   - `nutrition.solve_leg` performs an **exact** branch-and-bound search over whole-unit allocations using admissible lower bounds and a greedy feasible seed.
   - An `electrolyte` row's carbohydrate is invisible to the objective (`objective_carbs_g == 0`) while counted in nutrition totals, preventing tiny electrolyte packs from being abused for carb precision.
   - Sodium is penalised only outside the guidance band (`[low, high] mg/h`), flat inside it.
   - **Single-solver invariant:** `grid.solve_grid` pre-solves every per-leg dial combination in Python and embeds unit counts (never objective prices) into the desktop HTML. The embedded JS sums linear totals only, verified against Python via Node in `tests/test_jsmodel.py`.

4. **Weather & Cross-Check (`weather.py`, `thermal.py`, `conditions.py`, `crosscheck.py`):**
   - Temperatures are lapse-adjusted from the forecast elevation to course elevation (`6.5 °C/km` default). The freezing level is plotted separately and never used to infer surface lapse rate.
   - Feels-like uses JAG/TI wind chill on sustained wind when `T <= 10 °C` and `wind >= 4.8 km/h`. Nothing extrapolates past the forecast's time bounds.

5. **Outputs (`charts.py`, `report.py`, `mobile.py`, `packing.py`, `serve.py`):**
   - **Dataviz rules:** Diverging scales use a neutral grey midpoint; categorical palettes never wrap past 5 slots (`theme.categorical` raises); colour encodes entity rather than value/rank; no dual-axis charts; dark mode serialises every figure twice (`light` and `dark`).
   - **Self-contained offline outputs:** Desktop HTML embeds Plotly and CSS with zero runtime network fetches (except `POST /apply` gated behind `window.LEGWORK_SERVE` injected by `legwork serve`). Mobile HTML uses pure inline SVG (single `<defs>` course line referenced via `<use>`), light mode only, and stays strictly under 100 KB.
