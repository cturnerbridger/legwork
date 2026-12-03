"""Deterministic synthetic course, fuel, gear, weather, and results builders.

All test fixtures are generated from scratch so the test suite has zero
dependency on copyrighted course files, published finisher names, or real
third-party data.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
from pathlib import Path

from legwork_ultra.results import Edition


def write_gpx(
    path: Path,
    pts: list[tuple[float, float, float]],
    wpts: list[tuple[float, float, str, str, str]] = (),
    *,
    name: str = "Synthetic Course",
    ns: str | None = "http://www.topografix.com/GPX/1/1",
) -> Path:
    """Write a GPX track (and optional `<wpt>` list) to `path`."""
    ns_attr = f' xmlns="{ns}"' if ns else ""
    version = "1.0" if ns and "1/0" in ns else "1.1"
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<gpx version="{version}"{ns_attr}>',
    ]
    for lat, lon, wname, cmt, kind in wpts:
        lines.append(
            f'  <wpt lat="{lat:.6f}" lon="{lon:.6f}">'
            f"<ele>0.0</ele>"
            f"<name>{wname}</name>"
            f"<cmt>{cmt}</cmt>"
            f"<type>{kind}</type>"
            f"</wpt>"
        )
    lines.append(f"  <trk><name>{name}</name><trkseg>")
    for lat, lon, ele in pts:
        lines.append(
            f'    <trkpt lat="{lat:.6f}" lon="{lon:.6f}">'
            f"<ele>{ele:.2f}</ele></trkpt>"
        )
    lines.append("  </trkseg></trk>")
    lines.append("</gpx>")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def make_alpine_course(path: Path) -> Path:
    """Generate a ~96 km closed mountain loop with ~5,200 m climb and 9 waypoints.

    Point spacing is ~9.6 m with small high-frequency elevation jitter so raw
    ascent exceeds smoothed ascent and raw gradients exceed 100%, exercising the
    resampling and smoothing invariants without real GPX files.
    """
    n_pts = 10_000
    center_lat, center_lon = 46.20, 7.50
    # Radius ~15.3 km => circumference ~96.1 km.
    r_lat = 0.1375
    r_lon = 0.1985

    pts: list[tuple[float, float, float]] = []
    for i in range(n_pts):
        ang = 2.0 * math.pi * i / n_pts
        lat = center_lat + r_lat * math.sin(ang)
        lon = center_lon + r_lon * math.cos(ang)
        # Four major mountain climbs peaking around ~2,600 m plus a minor ridge,
        # plus small dips (<25 m), one real ~100 m saddle at i=3125 (~km 30.0)
        # inside the second climb, and high-frequency GPS jitter.
        saddle = -200.0 * math.exp(-((i - 3125) / 50.0) ** 2)
        base = (
            1100.0
            + 750.0 * (1.0 - math.cos(4.0 * ang))
            + 180.0 * math.sin(9.0 * ang)
            + 18.0 * math.sin(40.0 * ang)
            + saddle
        )
        jitter = 0.75 * math.sin(i * 1.9) + 0.45 * math.cos(i * 2.7)
        pts.append((lat, lon, base + jitter))
        # Inject realistic sub-metre GPS pause noise near i=1800 so raw
        # step gradients spike > 1000% and raw Tobler explodes without resampling.
        if i == 1800:
            for k in range(1, 41):
                pts.append((
                    lat + k * 0.0000012,
                    lon,
                    base + (6.0 if k % 2 else -6.0),
                ))

    # Waypoints: 7 with Food (8 food legs), 4 with Crew Access, 2 non-food.
    # Placed slightly off-vertex (~15 m) so snap_error_m is small but non-zero.
    specs = [
        (1250, "Pass Creek", "Timing, Food", "AID STATION"),
        (2500, "Alpine Refuge", "Timing, Food, Shelter, Crew Access, Time Gate (Fri 15:00)", "GENERIC"),
        (3500, "Windy Col", "Timing, Shelter, Time Gate (Fri 18:00)", "AID STATION"),
        (4400, "Valley Lodge", "Timing, Food, Crew Access, Sleeping, Time Gate (Fri 20:30)", "GENERIC"),
        (5600, "High Saddle", "Timing, Food, Shelter, Time Gate (Fri 23:45)", "AID STATION"),
        (6700, "Glacier Hut", "Timing, Food, Crew Access, Time Gate (Sat 03:30)", "GENERIC"),
        (7800, "Pine Station", "Timing, Food, Shelter, Crew Access, Time Gate (Sat 06:30)", "AID STATION"),
        (8800, "Meadow Check", "Timing, Food, Time Gate (Sat 08:30)", "AID STATION"),
        (9400, "Final Ridge", "Timing, Time Gate (Sat 09:30)", "AID STATION"),
    ]
    wpts = [
        (pts[idx][0] + 0.00012, pts[idx][1], name, cmt, kind)
        for idx, name, cmt, kind in specs
    ]
    return write_gpx(path, pts, wpts, name="Alpine 100")


def make_products_csv(path: Path) -> Path:
    """Write a generic 6-product shelf covering every product category."""
    path.write_text(
        "\n".join([
            "name,unit_g,kcal,carbs_g,sodium_mg,caffeine_mg,category,ml_per_unit",
            "Isotonic Drink Mix,54,200,51,630,0,drink_mix,500",
            "Energy Bar,68,256,38,172,0,bar,",
            "Energy Gel,40,90,23,16,0,gel,",
            '"Savoury Bites, mini pack",24,120,16,136,0,savoury,',
            "Caffeine Tablet,1.6,0,0,0,50,tablet,",
            "Salt Capsule,1.3,0,0,250,0,electrolyte,0",
        ]) + "\n",
        encoding="utf-8",
    )
    return path


def make_gear_csv(path: Path) -> Path:
    """Write a generic mandatory/optional trail kit CSV."""
    path.write_text(
        "\n".join([
            "item,grams,carried,mandatory",
            "Race vest,340,pack,yes",
            "Waterproof jacket,280,pack,yes",
            "Waterproof overtrousers,180,pack,yes",
            "Thermal top,190,pack,yes",
            "Warm hat,42,pack,yes",
            "Gloves,38,pack,yes",
            "Head torch,95,pack,yes",
            "Spare batteries,48,pack,yes",
            "Survival blanket,55,pack,yes",
            "Whistle,8,pack,yes",
            "Mobile phone,190,pack,yes",
            "Soft flasks (pair),90,pack,yes",
            "Power bank,180,pack,no",
            "First-aid kit,64,pack,no",
            "Trail shoes,580,worn,yes",
            "Running shorts,110,worn,yes",
            "Technical tee,120,worn,yes",
            "Socks,52,worn,yes",
            "GPS watch,52,worn,no",
            "Trekking poles,480,hand,no",
        ]) + "\n",
        encoding="utf-8",
    )
    return path


def make_weather_fixtures(windguru_path: Path, open_meteo_path: Path) -> None:
    """Write a Windguru markdown paste and matching Open-Meteo models JSON.

    Friday 09h–15h temperatures in the Windguru table deliberately sit cold
    (0–3 C, 1.5k freezing level) against warmer models (10–14 C) so the
    cross-check disagreement pipeline fires deterministically.
    """
    wg_lines = [
        "**Updated:** 21.9. 11:30 UTC",
        "**Location:** Alpine Pass, 46.2000, 7.5000, 1900 m",
        "**Source:** https://www.windguru.cz/000000",
        "",
        "| Date | Time | Wind speed (knots) | Wind gusts (knots) | Arrow Direction (Heading) | Wind Origin (Blowing from) | Temperature (°C) | 0° isotherm (m) | Cloud cover (%) High / Mid / Low |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        "| **Fr 25.** | 07h | 2 | 7 | **W** | E | 3 | 2.5k | 9 / – / – |",
        "|  | 09h | 5 | 12 | **NNE** | SSW | 0 | 1.8k | – / 38 / – |",
        "|  | 11h | 7 | 14 | **NE** | SW | 1 | 1.5k | 7 / 34 / – |",
        "|  | 13h | 7 | 17 | **NNW** | SSE | 1 | 1.5k | 7 / 12 / – |",
        "|  | 15h | 8 | 16 | **N** | S | 3 | 1.7k | – / – / – |",
        "|  | 17h | 8 | 17 | **NW** | SE | 6 | 2.3k | – / – / – |",
        "|  | 19h | 5 | 14 | **W** | E | 6 | 3k | – / – / – |",
        "|  | 21h | 1 | 10 | **SSE** | NNW | 6 | 3k | – / – / – |",
        "| **Sa 26.** | 03h | 2 | 9 | **SSE** | NNW | 5 | 3.2k | – / – / – |",
        "|  | 05h | 2 | 8 | **SSE** | NNW | 5 | 3.2k | – / – / – |",
        "|  | 07h | 2 | 5 | **SW** | NE | 6 | 3.4k | 55 / – / – |",
        "|  | 09h | 4 | 8 | **NNE** | SSW | 5 | 2.7k | 22 / – / – |",
        "|  | 11h | 10 | 15 | **N** | S | 4 | 1.9k | – / 38 / 10 |",
        "|  | 13h | 3 | 8 | **NNE** | SSW | 6 | 2.1k | – / 16 / – |",
        "|  | 15h | 10 | 17 | **NNW** | SSE | 7 | 2.2k | 13 / – / – |",
    ]
    windguru_path.write_text("\n".join(wg_lines) + "\n", encoding="utf-8")

    # Hourly Open-Meteo single-runs JSON spanning Sep 24 00:00 to Sep 27 00:00 (UTC+2).
    t0 = dt.datetime(2026, 9, 24, 0, 0)
    times = []
    gfs, icon, ecmwf = [], [], []
    for h in range(73):
        when = t0 + dt.timedelta(hours=h)
        times.append(when.strftime("%Y-%m-%dT%H:%M"))
        diurnal = 4.5 * math.sin((when.hour - 7) * math.pi / 12.0)
        base = 8.0 + diurnal
        gfs.append(round(base + 0.4, 1))
        icon.append(round(base - 0.3, 1))
        ecmwf.append(round(base + 0.1, 1))

    payload = {
        "latitude": 46.20,
        "longitude": 7.50,
        "utc_offset_seconds": 7200,
        "timezone": "Europe/Zurich",
        "elevation": 1900.0,
        "hourly_units": {
            "time": "iso8601",
            "temperature_2m_gfs_seamless": "°C",
            "temperature_2m_icon_seamless": "°C",
            "temperature_2m_ecmwf_ifs025": "°C",
        },
        "hourly": {
            "time": times,
            "temperature_2m_gfs_seamless": gfs,
            "temperature_2m_icon_seamless": icon,
            "temperature_2m_ecmwf_ifs025": ecmwf,
        },
    }
    open_meteo_path.write_text(json.dumps(payload), encoding="utf-8")


def make_results_fixtures(directory: Path) -> tuple[Edition, ...]:
    """Create two synthetic finisher CSVs: one full course, one shortened."""
    p24 = directory / "results_2024.csv"
    with p24.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Pl", "Pet", "Name", "Tempo", "Anno"])
        for i in range(120):
            # 14.0 h to 30.0 h linearly, median ~22.0 h.
            sec = int((14.0 + i * 16.0 / 119.0) * 3600)
            hh, rem = divmod(sec, 3600)
            mm, ss = divmod(rem, 60)
            w.writerow([i + 1, 100 + i, f"Runner {i + 1:03d}", f"{hh:02d}:{mm:02d}:{ss:02d}", 1980 + (i % 25)])

    p25 = directory / "results_2025_short.csv"
    with p25.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Pl.", "Pet.", "Name", "Tempo", "Anno.", "Nat.", ""])
        for i in range(130):
            # 9.5 h to 24.5 h linearly, median ~17.0 h (~5h faster).
            sec = int((9.5 + i * 15.0 / 129.0) * 3600)
            hh, rem = divmod(sec, 3600)
            mm, ss = divmod(rem, 60)
            w.writerow([i + 1, 500 + i, f"Short Runner {i + 1:03d}", f"{hh:02d}:{mm:02d}:{ss:02d}", 1982 + (i % 20), "CH", ""])

    return (
        Edition(
            year=2024,
            filename=str(p24),
            course_km=96.0,
            full_course=True,
            note="Full course.",
        ),
        Edition(
            year=2025,
            filename=str(p25),
            course_km=80.0,
            full_course=False,
            note="Shortened to 80 km due to weather. Not comparable with a full-course year.",
        ),
    )


def make_flat_course(path: Path) -> Path:
    pts = []
    for i in range(1001):
        ang = 2 * math.pi * i / 1000
        pts.append((51.5 + 0.143 * math.sin(ang), -0.1 + 0.230 * math.cos(ang), 20.0 + 15.0 * math.sin(ang * 4)))
    return write_gpx(path, pts, name="Flat 100K")


def make_out_and_back_course(path: Path) -> Path:
    half = [
        (39.2 + (i / 400.0) * 0.36, -120.2, 1800.0 + 900.0 * math.sin((i / 400.0) * math.pi))
        for i in range(401)
    ]
    pts = half + list(reversed(half[:-1]))
    return write_gpx(path, pts, name="Out and Back 80K")


def make_us_western_course(path: Path) -> Path:
    pts = []
    for i in range(1601):
        f = i / 1600.0
        pts.append((39.2 - f * 0.65, -120.24 - f * 0.85, 1900.0 - 1500.0 * f + 450.0 * math.sin(f * 6 * math.pi)))
    wpts = [
        (pts[400][0], pts[400][1], "Canyon", "", "AID"),
        (pts[800][0], pts[800][1], "Bluff", "", "AID"),
        (pts[1200][0], pts[1200][1], "Forest", "", "AID"),
    ]
    return write_gpx(path, pts, wpts, name="Sierra 100")


def make_southern_hemi_course(path: Path) -> Path:
    pts = []
    for i in range(1001):
        f = i / 1000.0
        pts.append((-38.15 - f * 0.45, 176.25 + f * 0.55, 300.0 + 350.0 * math.sin(f * 5 * math.pi) + 200.0 * f))
    wpts = [
        (pts[333][0], pts[333][1], "Lake Stop", "Food", "AID"),
        (pts[666][0], pts[666][1], "Forest Stop", "Food", "AID"),
    ]
    return write_gpx(path, pts, wpts, name="Southern Trail")


def make_sparse_course(path: Path) -> Path:
    pts = []
    for i in range(501):
        f = i / 500.0
        pts.append((45.9 + f * 0.45, 6.86, 1000.0 + 600.0 * abs(math.sin(f * 4 * math.pi))))
    return write_gpx(path, pts, name="Sparse 50K")


def make_arctic_course(path: Path) -> Path:
    pts = []
    for i in range(601):
        f = i / 600.0
        pts.append((69.65 + f * 0.25, 18.95 + f * 0.4, 50.0 + 700.0 * abs(math.sin(f * 3 * math.pi))))
    return write_gpx(path, pts, name="Arctic Trail")
