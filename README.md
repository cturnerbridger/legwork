# legwork

Offline command-line race planner for trail and mountain ultras.

Given a GPX track, a start time, and a target finish duration, `legwork` builds:

1. **A self-contained HTML planning report** (single ~5 MB file, embedded Plotly + CSS, works offline): hour-by-hour terrain pacing, climb inventory, gradient distribution, Tobler comparison model, aid station ETAs & cut-offs, interactive fuelling dials, pack-weight curve, elevation-adjusted weather, and optional past-edition placement charts.
2. **A featherweight mobile cue-card deck** (`<out>-mobile.html`, under 100 KB, light mode, pure inline SVG, offline PWA shell + Wake Lock) designed to be read on a phone in flight mode on the trail.
3. **A packing list CSV** (`<out>-packing.csv`) detailing the start-line pack and what is eaten on each leg.

## Scope & Honest Model Limits

`legwork` is built for technical runners planning **trail and mountain ultras of roughly 50 km to 30 hours (at most one night)**. It does not attempt to model everything:

- **Reverse-engineered pacing:** The base Jones–Ross coefficients (`11 km/h` flat, `900 m/h` up, `1,800 m/h` down) were backed out of published Tour du Mont Blanc guidebook totals rather than published directly. All three scale uniformly to hit your target finish time.
- **Borrowed fatigue curve:** Defaults to `--fatigue 27` (27% slower at the finish than the start, linear from the gun), informed by ultra-trail studies that include stopped time. Set `--fatigue 0` to turn it off.
- **Moving time only:** Station stop durations are not modelled. Every ETA is stop-free moving time, so every stop pushes arrivals closer to cut-offs.
- **One circadian caffeine trough:** Caffeine placement targets dusk onset and the single longest overlap with the `03:00–05:00` circadian low. Multi-night races (>1 night) have no sleep model.
- **No sweat rate or heat index:** Sodium is solved to a configurable guidance band (default `300–800 mg/h`), and fluid intake is reported/flagged rather than prescribed.
- **No live network fetching:** Weather forecasts and Open-Meteo cross-checks are read strictly from local files you save.

## Installation

Requires Python 3.11+.

```bash
pip install git+https://github.com/cturnerbridger/legwork
```

Or from a local clone:

```bash
pip install -e ".[dev]"
```

## Quickstart

Minimal run with only a GPX file:

```bash
legwork --gpx course.gpx --hours 22 --start "2027-09-24T08:00" --tz 2
```

> **Note:** Always pass `--tz` (UTC offset in hours) for your race's local timezone so sunrise, sunset, and darkness hours are accurate. It defaults to `0` (UTC).

With a `race.toml` in your working directory, simply run:

```bash
legwork
```

`examples/sample-race/` is a complete setup that runs as shipped, on a synthetic course with a sample forecast:

```bash
cd examples/sample-race
legwork
```

To tune the report's fuelling and gear dials interactively in a browser and push changes straight back onto the mobile cue cards and packing CSV:

```bash
legwork serve
```

## Input Files

All inputs except the GPX track and `--start` are optional; missing optional sections are cleanly omitted from the report.

### 1. `race.toml`

Auto-discovered in the working directory or passed via `--race path/to/race.toml`. Explicit CLI flags always override `race.toml`.

```toml
name = "High Ridge 100"
gpx = "course.gpx"
start = "2027-09-24T08:00"
hours = 22.0
tz = 2.0
fatigue = 27.0
out = "high-ridge-plan.html"
advertised_km = 100.0
advertised_ascent_m = 5500.0
stations = "stations.csv"
nutrition = "nutrition.csv"
gear = "gear.csv"
weather = "windguru_forecast.md"
crosscheck = "open_meteo_forecast.json"
forecast_ele = 1850.0
lapse_rate = 6.5

[[editions]]
year = 2024
file = "results_2024.csv"
course_km = 100.0
full_course = true
note = "Full course."
# Optional column header mapping:
# columns = { time = "Finish Time", place = "Pos", name = "Runner" }
```

### 2. Aid Stations (`stations.csv` or GPX `<wpt>`)

By default, `legwork` reads `<wpt>` tags from the GPX file. Because most public race GPX files lack structured station metadata (and global lat/lon snapping collapses repeated passes on out-and-back or lapped courses), you can provide `stations.csv`:

```csv
name,km,capabilities,cutoff
River Crossing,18.5,Food,
Summit Hut,42.0,"Food, Crew, Shelter",Fri 18:30
Turnaround,50.0,Timing,20:00
River Crossing (return),81.5,Food,Sat 04:00
```

- `km` places the station directly along the track distance (falling back to `lat,lon` if `km` is blank).
- Blank `capabilities` defaults to `Food`. Recognised tokens include `Food` (or `Water`), `Crew` (or `Crew Access`), `Shelter`, `Sleeping`, `Timing`.
- `cutoff` accepts `HH:MM` or `Day HH:MM` (e.g. `Sat 03:30`).

### 3. Nutrition (`nutrition.csv`)

```csv
name,unit_g,kcal,carbs_g,sodium_mg,caffeine_mg,category,ml_per_unit
Isotonic Drink Mix,54,200,51,630,0,drink_mix,500
Energy Bar,68,256,38,172,0,bar,
Energy Gel,40,90,23,16,0,gel,
Savoury Crackers,24,120,16,136,0,savoury,
Caffeine Tablet,1.6,0,0,0,50,tablet,
Salt Capsule,1.3,0,0,250,0,electrolyte,0
```

- Valid categories: `drink_mix`, `bar`, `gel`, `savoury`, `tablet`, `electrolyte`.
- `ml_per_unit` is optional (blank defaults to `500` for `drink_mix` and `electrolyte`, `0` otherwise; swallowed electrolyte capsules should specify `0`).

### 4. Gear (`gear.csv`)

```csv
item,grams,carried,mandatory
Race vest,340,pack,yes
Waterproof jacket,280,pack,yes
Power bank,180,pack,no
Trail shoes,580,worn,yes
Trekking poles,480,hand,no
```

- `carried`: `pack`, `worn`, or `hand`. Start-line pack weight includes food + `pack` gear (excluding fluid, `worn`, and `hand`).

### 5. Weather & Model Cross-Check (Offline)

Pass either a saved **Open-Meteo hourly JSON** file (`--weather forecast.json`) or a **Windguru forecast table pasted as markdown** (`--weather windguru_forecast.md`).

A Windguru file is a markdown table with one row per reading. Columns are read **by position**; the header row's wording is not checked:

| # | Column | Example |
|---|---|---|
| 1 | Day number, on the first row of each day (other rows leave it blank) | `**Fr 24.**` |
| 2 | Hour, in **local race time**: the same clock as `--start` | `09h` |
| 3 | Wind speed, knots | `6` |
| 4 | Gusts, knots | `11` |
| 5 | Direction the wind blows towards | `**NE**` |
| 6 | Direction the wind blows from | `SW` |
| 7 | Temperature at the forecast point, °C | `7` |
| 8 | Freezing level: `3.2k`, `1800`, or `–` for none | `3.2k` |
| 9 | Cloud cover %, high / mid / low, `–` for a layer with none (optional) | `12 / – / –` |

The month and year come from `--start`; when the day number goes down, the month rolls over. Three optional lines above the table describe the forecast:

```markdown
**Updated:** 22.9. 06:00 UTC
**Location:** Sample Pass, 46.2000, 7.5000, 1900 m
**Source:** https://www.windguru.cz/<spot id>
```

The height in `**Location:**` is what carries temperatures up and down the course at the lapse rate (`--lapse-rate`, default 6.5 °C per km). `--forecast-ele` sets or overrides it; with neither, the forecast is shown not adjusted for elevation, and the report says so. `examples/sample-race/windguru_forecast.md` is a complete example.

When using Windguru markdown, `legwork` prints an Open-Meteo multi-model URL (`gfs_seamless`, `icon_seamless`, `ecmwf_ifs025`). Save that JSON response locally and pass `--crosscheck models.json` to flag hours where the forecast disagrees with independent weather models beyond empirical tolerances (`7.1 °C` daylight, `9.6 °C` after dark).

## Licence

MIT — see [LICENSE](LICENSE).
