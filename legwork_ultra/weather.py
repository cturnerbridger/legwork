"""Parse a Windguru forecast table and read it at any moment.

The file is markdown as Windguru's export writes it: a table of two-hourly
readings, and optionally three header lines saying when it was issued, where
the forecast point is, and where the live page lives. The location is a fact
about the forecast, not about the race, so it travels in the file.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .thermal import KT_TO_KMH

#: Cells that mean "no value" in Windguru's export.
_BLANK = {"", "-", "–", "—"}

_HEADER = re.compile(r"^\*\*(Updated|Location|Source):\*\*\s*(.*?)\s*$")
_LOCATION = re.compile(
    r"^(?P<name>.+?),\s*(?P<lat>-?\d+(?:\.\d+)?),\s*(?P<lon>-?\d+(?:\.\d+)?)"
    r"(?:,\s*(?P<ele>-?\d+(?:\.\d+)?)\s*m)?$")
_SEPARATOR = re.compile(r"^\|[\s:|-]+\|$")

Cloud = tuple[int | None, int | None, int | None]


@dataclass(frozen=True)
class WeatherForecast:
    """One reading of the forecast, at the forecast point's own elevation."""
    time: dt.datetime
    wind_speed_kt: float
    wind_gust_kt: float
    heading: str
    origin: str
    temp_c: float
    freezing_m: float | None
    cloud_pct: Cloud

    @property
    def wind_str(self) -> str:
        return f"{self.wind_speed_kt:.0f} ({self.wind_gust_kt:.0f}) kt {self.heading}"


@dataclass(frozen=True)
class Forecast:
    """The readings, and whatever the file says about where they were made.

    Every header field is optional. A file without a location still loads;
    it simply cannot be carried to another elevation.
    """
    rows: tuple[WeatherForecast, ...]
    name: str | None = None
    lat: float | None = None
    lon: float | None = None
    ele_m: float | None = None
    updated: str | None = None
    source_url: str | None = None

    def __len__(self) -> int:
        return len(self.rows)


@dataclass(frozen=True)
class Readings:
    """The forecast at arbitrary moments, one entry per moment asked for.

    Numbers are linear in time between the readings either side; categories
    take the nearest reading. Outside the forecast's first and last reading
    every number is NaN and every category None: a forecast is never stretched
    past its ends.
    """
    temp_c: np.ndarray
    wind_kt: np.ndarray
    gust_kt: np.ndarray
    freezing_m: np.ndarray
    heading: tuple[str | None, ...]
    origin: tuple[str | None, ...]
    cloud_pct: tuple[Cloud | None, ...]


def _clean_cell(cell: str) -> str:
    """Strip markdown formatting and whitespace."""
    s = cell.strip()
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\*([^*]+)\*", r"\1", s)
    return s.strip()


def _metres(cell: str) -> float | None:
    """A freezing level as Windguru prints it: `2.5k`, `3k`, `1800`, or `–`."""
    s = cell.strip().lower().removesuffix("m").strip()
    if s in _BLANK:
        return None
    if s.endswith("k"):
        return float(s[:-1]) * 1000.0
    return float(s)


def _cloud(cell: str) -> Cloud:
    """`high / mid / low` percentages, `–` for a layer with none."""
    parts = [p.strip() for p in cell.split("/")]
    values = [None if p in _BLANK else int(p) for p in parts[:3]]
    values += [None] * (3 - len(values))
    return (values[0], values[1], values[2])


def _location(text: str) -> tuple[str | None, float | None,
                                  float | None, float | None]:
    """`Name, lat, lon, 1881 m` into its parts; the elevation may be absent."""
    m = _LOCATION.match(text)
    if m is None:
        return (text or None), None, None, None
    ele = m.group("ele")
    return (m.group("name").strip(), float(m.group("lat")),
            float(m.group("lon")), float(ele) if ele else None)


def load_forecast(path: Path | str, year: int, month: int) -> Forecast:
    """Read a Windguru markdown export.

    `year` and `month` place the first reading: the table carries day numbers
    only. When the day number falls, the month rolls forward, so a race that
    starts on the 30th does not have its second day placed a month early.

    A file that yields no readings is an error. A table that parses to nothing
    is a broken table, not a forecast of no weather.
    """
    p = Path(path)
    header: dict[str, str] = {}
    rows: list[WeatherForecast] = []
    day: int | None = None

    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        m = _HEADER.match(line)
        if m:
            header[m.group(1)] = m.group(2)
            continue
        if not line.startswith("|") or _SEPARATOR.match(line):
            continue

        parts = [_clean_cell(c) for c in line.strip("|").split("|")]
        if len(parts) < 8:
            continue

        day_match = re.search(r"(\d{1,2})", parts[0])
        if day_match:
            new_day = int(day_match.group(1))
            if day is not None and new_day < day:
                month += 1
                if month > 12:
                    month, year = 1, year + 1
            day = new_day
        hour_match = re.match(r"(\d{1,2})", parts[1])
        if day is None or hour_match is None:
            continue

        try:
            rows.append(WeatherForecast(
                time=dt.datetime(year, month, day, int(hour_match.group(1))),
                wind_speed_kt=float(parts[2]),
                wind_gust_kt=float(parts[3]),
                heading=parts[4],
                origin=parts[5],
                temp_c=float(parts[6]),
                freezing_m=_metres(parts[7]),
                cloud_pct=(_cloud(parts[8]) if len(parts) > 8
                           else (None, None, None)),
            ))
        except ValueError:
            continue

    if not rows:
        raise ValueError("no forecast rows in {}".format(p))

    name, lat, lon, ele = _location(header.get("Location", ""))
    source = header.get("Source") or None
    if source is not None and not source.startswith(("https://", "http://")):
        source = None
    return Forecast(
        rows=tuple(sorted(rows, key=lambda r: r.time)),
        name=name, lat=lat, lon=lon, ele_m=ele,
        updated=header.get("Updated") or None,
        source_url=source,
    )


_COMPASS_16 = (
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
)


def _to_knots(value: float, unit: str) -> float:
    u = unit.strip().casefold()
    if u in ("kn", "kt", "kts", "knots"):
        return value
    if u in ("m/s", "ms-1"):
        return value * 3.6 / KT_TO_KMH
    if u in ("mph",):
        return value * 1.609344 / KT_TO_KMH
    return value / KT_TO_KMH  # Open-Meteo default: km/h


def _first_hourly_key(hourly: dict, candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in hourly:
            return c
    for c in candidates:
        for k in hourly:
            if k.startswith(c + "_"):
                return k
    return None


def load_open_meteo_forecast(
    path: Path | str, tz_hours: float = 0.0
) -> Forecast:
    """Read a saved Open-Meteo hourly JSON response as a primary forecast.

    Offline only: nothing fetches it. Uses `temperature_2m`, and optionally
    `wind_speed_10m` / `windspeed_10m`, `wind_gusts_10m`, `wind_direction_10m`,
    `freezing_level_height`, and `cloud_cover_{high,mid,low}` when present.
    """
    p = Path(path)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise ValueError(f"{p}: not an Open-Meteo JSON response ({err})") from None
    if d.get("error"):
        raise ValueError(
            f"{p}: Open-Meteo refused the request: {d.get('reason', 'no reason given')}"
        )
    hourly = d.get("hourly", {})
    units = d.get("hourly_units", {})
    times_raw = hourly.get("time") or []
    temp_key = _first_hourly_key(hourly, ("temperature_2m",))
    if not times_raw or temp_key is None:
        raise ValueError(f"{p}: no hourly temperature_2m series")
    if units.get(temp_key, "°C") != "°C":
        raise ValueError(
            f"{p}: {temp_key} is in {units.get(temp_key)}; save it in °C"
        )

    wind_key = _first_hourly_key(hourly, ("wind_speed_10m", "windspeed_10m"))
    gust_key = _first_hourly_key(hourly, ("wind_gusts_10m", "windgusts_10m"))
    dir_key = _first_hourly_key(hourly, ("wind_direction_10m", "winddirection_10m"))
    freeze_key = _first_hourly_key(hourly, ("freezing_level_height",))
    ch_key = _first_hourly_key(hourly, ("cloud_cover_high",))
    cm_key = _first_hourly_key(hourly, ("cloud_cover_mid",))
    cl_key = _first_hourly_key(hourly, ("cloud_cover_low",))

    wind_unit = units.get(wind_key, "km/h") if wind_key else "km/h"
    gust_unit = units.get(gust_key, wind_unit) if gust_key else wind_unit
    shift = dt.timedelta(seconds=tz_hours * 3600.0 - d.get("utc_offset_seconds", 0))

    rows: list[WeatherForecast] = []
    for idx, ts in enumerate(times_raw):
        t_val = hourly[temp_key][idx]
        if t_val is None:
            continue
        w_val = (
            hourly[wind_key][idx]
            if wind_key and idx < len(hourly[wind_key])
            else None
        )
        wind_kt = _to_knots(float(w_val), wind_unit) if w_val is not None else 0.0
        g_val = (
            hourly[gust_key][idx]
            if gust_key and idx < len(hourly[gust_key])
            else None
        )
        gust_kt = (
            _to_knots(float(g_val), gust_unit) if g_val is not None else wind_kt
        )
        d_val = (
            hourly[dir_key][idx]
            if dir_key and idx < len(hourly[dir_key])
            else None
        )
        heading = (
            _COMPASS_16[int((float(d_val) % 360.0) / 22.5 + 0.5) % 16]
            if d_val is not None else ""
        )
        f_val = (
            hourly[freeze_key][idx]
            if freeze_key and idx < len(hourly[freeze_key])
            else None
        )
        freezing_m = float(f_val) if f_val is not None else None

        def _cloud_idx(key: str | None) -> int | None:
            if not key or idx >= len(hourly[key]):
                return None
            v = hourly[key][idx]
            return None if v is None else int(round(float(v)))

        rows.append(
            WeatherForecast(
                time=dt.datetime.fromisoformat(ts) + shift,
                wind_speed_kt=wind_kt,
                wind_gust_kt=gust_kt,
                heading=heading,
                origin="",
                temp_c=float(t_val),
                freezing_m=freezing_m,
                cloud_pct=(
                    _cloud_idx(ch_key),
                    _cloud_idx(cm_key),
                    _cloud_idx(cl_key),
                ),
            )
        )

    if not rows:
        raise ValueError(f"no valid forecast rows in {p}")

    ele = d.get("elevation")
    return Forecast(
        rows=tuple(sorted(rows, key=lambda r: r.time)),
        name=None,
        lat=d.get("latitude"),
        lon=d.get("longitude"),
        ele_m=None if ele is None else float(ele),
        updated=None,
        source_url=None,
    )


def interpolate(forecast: Forecast, start: dt.datetime, seconds) -> Readings:
    """The forecast at `start + seconds`, for each of `seconds`."""
    t = np.atleast_1d(np.asarray(seconds, dtype=float))
    times = np.array([(r.time - start).total_seconds() for r in forecast.rows])

    def linear(values) -> np.ndarray:
        return np.interp(t, times, np.asarray(values, dtype=float),
                         left=np.nan, right=np.nan)

    inside = (t >= times[0]) & (t <= times[-1])
    after = np.clip(np.searchsorted(times, t), 0, len(times) - 1)
    before = np.clip(after - 1, 0, len(times) - 1)
    nearest = np.where(np.abs(times[after] - t) < np.abs(t - times[before]),
                       after, before)

    def pick(attr: str) -> tuple:
        return tuple(getattr(forecast.rows[k], attr) if ok else None
                     for k, ok in zip(nearest, inside))

    return Readings(
        temp_c=linear([r.temp_c for r in forecast.rows]),
        wind_kt=linear([r.wind_speed_kt for r in forecast.rows]),
        gust_kt=linear([r.wind_gust_kt for r in forecast.rows]),
        freezing_m=linear([np.nan if r.freezing_m is None else r.freezing_m
                           for r in forecast.rows]),
        heading=pick("heading"),
        origin=pick("origin"),
        cloud_pct=pick("cloud_pct"),
    )
