"""Hold a pasted forecast against independent models.

A forecast pasted by hand can be wrong in a way nothing inside it proves. A
forecast can read 0 to 3 C at an alpine pass through the middle of race day
where three independent models read 4 to 13 C, while its freezing level drops
to match, so the cold sits in both columns. The one sign inside it -- a
freezing level below a pass reading above zero -- can also happen in genuine
forecasts at other heights, so it cannot be made a rule.
So the check is external: the paste against a file of other models'
temperatures for the same point and days, saved from Open-Meteo. Nothing here
fetches it. `models_url_for` says what to save and the runner saves it.

A reading *disagrees* when the paste sits further outside the models' range
than a genuine forecast does. How far that is was measured, not picked: three
models this check never reads (GEM, UKMO, JMA) held against the range of the
three it does, each made the same number of days ahead, hourly through a year
at three mountain sites. The tolerances are the 99th percentile of that
distance, split at sunrise and sunset, at whichever of one to five days ahead
was widest. The derivation is in
docs/superpowers/specs/2026-09-28-forecast-cross-check-design.md.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .solar import solar_day
from .thermal import STANDARD_LAPSE_C_PER_KM, lapse_adjust
from .weather import Forecast, WeatherForecast

#: In daylight a genuine fourth forecast lands further than this outside the
#: range of the three in one hour in a hundred. Widest at three days ahead.
DAY_TOLERANCE_C = 7.1

#: After dark genuine forecasts stray further, so the bar is higher. Widest at
#: four days ahead.
DARK_TOLERANCE_C = 9.6

#: The range the tolerances were measured against: NOAA's, DWD's and ECMWF's
#: global models, by their Open-Meteo names. A file carrying others is still
#: read, and checked against numbers nobody measured for it.
DEFAULT_MODELS = ("gfs_seamless", "icon_seamless", "ecmwf_ifs025")

#: Printed for the runner to open, never fetched.
FORECAST_API = "https://api.open-meteo.com/v1/forecast"

_TEMPERATURE = "temperature_2m"


@dataclass(frozen=True)
class Models:
    """Hourly 2 m temperatures from several models at one point.

    `temp_c` has a row per model and a column per hour, NaN where a model has
    no value. Times are on the plan's clock, not the file's.
    """
    names: tuple[str, ...]
    time: tuple[dt.datetime, ...]
    temp_c: np.ndarray
    lat: float | None
    lon: float | None
    ele_m: float | None


@dataclass(frozen=True)
class Reading:
    """One reading of the paste that the race reads, beside the models then.

    `low_c` and `high_c` are the lowest and highest model at that moment,
    carried to the paste's height; `models` is how many had a value. `reach`
    is where the plan reads it: from the reading before to the reading after,
    and no further than itself at either end of the paste.
    """
    time: dt.datetime
    paste_c: float
    low_c: float
    high_c: float
    models: int
    light: bool
    tolerance_c: float
    reach: tuple[dt.datetime, dt.datetime]

    def shapes(self, start: dt.datetime, end: dt.datetime) -> bool:
        """Whether the plan reads this reading anywhere from `start` to
        `end`."""
        return _touches(self.reach, self.time, start, end)

    @property
    def checked(self) -> bool:
        """A range needs two ends."""
        return self.models >= 2

    @property
    def gap_c(self) -> float:
        """How far the paste sits outside the models' range; 0 inside it."""
        if not self.checked:
            return math.nan
        return max(0.0, self.low_c - self.paste_c, self.paste_c - self.high_c)

    @property
    def disagrees(self) -> bool:
        return self.checked and self.gap_c > self.tolerance_c


@dataclass(frozen=True)
class CrossCheck:
    """Every reading the race reads, and the models it was held against."""
    readings: tuple[Reading, ...]
    models: Models
    paste_ele_m: float | None

    @property
    def checked(self) -> tuple[Reading, ...]:
        return tuple(r for r in self.readings if r.checked)

    @property
    def disagreements(self) -> tuple[Reading, ...]:
        return tuple(r for r in self.readings if r.disagrees)

    @property
    def worst(self) -> Reading | None:
        """The checked reading furthest outside the models, or None."""
        return max(self.checked, key=lambda r: r.gap_c, default=None)

    def disagreements_between(self, start: dt.datetime,
                              end: dt.datetime) -> tuple[Reading, ...]:
        """The disagreements the plan reads anywhere from `start` to `end`:
        a leg's, say, when the leg's own numbers are what is in doubt."""
        return tuple(r for r in self.disagreements if r.shapes(start, end))


def which_way(readings: tuple[Reading, ...]) -> str | None:
    """"warmer" when the models read above the paste at every one of
    `readings`, "colder" when below at every one, and None otherwise."""
    if readings and all(r.paste_c < r.low_c for r in readings):
        return "warmer"
    if readings and all(r.paste_c > r.high_c for r in readings):
        return "colder"
    return None


def load_models(path: Path | str, tz_hours: float) -> Models:
    """Read an Open-Meteo forecast response saved as JSON.

    Every hourly `temperature_2m` series is one model, named by the rest of
    its key; the plain key, Open-Meteo's own pick for the point, is called
    `best_match`. Times move from the point's clock to UTC plus `tz_hours`,
    the clock the plan keeps.
    """
    p = Path(path)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise ValueError("{}: not an Open-Meteo JSON response ({})".format(
            p, err)) from None
    if d.get("error"):
        raise ValueError("{}: Open-Meteo refused the request: {}".format(
            p, d.get("reason", "no reason given")))
    hourly = d.get("hourly", {})
    units = d.get("hourly_units", {})
    keys = [k for k in hourly
            if k == _TEMPERATURE or k.startswith(_TEMPERATURE + "_")]
    if not keys:
        raise ValueError("{}: no temperature_2m series".format(p))
    for k in keys:
        unit = units.get(k, "°C")
        if unit != "°C":
            raise ValueError("{}: {} is in {}; save it in °C".format(p, k, unit))

    shift = dt.timedelta(
        seconds=tz_hours * 3600.0 - d.get("utc_offset_seconds", 0))
    ele = d.get("elevation")
    return Models(
        names=tuple("best_match" if k == _TEMPERATURE
                    else k[len(_TEMPERATURE) + 1:] for k in keys),
        time=tuple(dt.datetime.fromisoformat(t) + shift
                   for t in hourly["time"]),
        temp_c=np.array([[math.nan if v is None else v for v in hourly[k]]
                         for k in keys], dtype=float),
        lat=d.get("latitude"), lon=d.get("longitude"),
        ele_m=None if ele is None else float(ele),
    )


def _touches(reach: tuple[dt.datetime, dt.datetime], time: dt.datetime,
             start: dt.datetime, end: dt.datetime) -> bool:
    """Whether a reading the plan reads strictly inside `reach`, and exactly
    at `time`, is read anywhere from `start` to `end`."""
    return (reach[0] < end and reach[1] > start) or start <= time <= end


def _race_rows(forecast: Forecast, start: dt.datetime, finish: dt.datetime
               ) -> tuple[tuple[WeatherForecast, tuple[dt.datetime,
                                                       dt.datetime]], ...]:
    """The readings the plan interpolates from, each with its reach: from
    the reading before it to the reading after, or itself at either end of
    the paste. A reading counts when its reach overlaps the race."""
    rows = forecast.rows
    keep = []
    for i, r in enumerate(rows):
        reach = (rows[i - 1].time if i > 0 else r.time,
                 rows[i + 1].time if i + 1 < len(rows) else r.time)
        if _touches(reach, r.time, start, finish):
            keep.append((r, reach))
    return tuple(keep)


def cross_check(forecast: Forecast, models: Models, start: dt.datetime,
                finish: dt.datetime, *, lat: float, lon: float,
                tz_hours: float,
                lapse_c_per_km: float = STANDARD_LAPSE_C_PER_KM,
                forecast_ele: float | None = None) -> CrossCheck:
    """The paste's readings that the race reads, each beside the models.

    The models are read at each reading's moment, linearly between their own
    hours and never past their ends, and carried by the lapse rate from their
    height to the paste's: `forecast_ele` if given, else the file's. Where
    the paste's height is unknown they stay where they are, as the paste
    does. Light is official sunrise to sunset at `lat`, `lon`; where the sun
    does not cross the horizon the dark tolerance applies, the wider of the
    two, because neither was measured there.
    """
    paste_ele = forecast_ele if forecast_ele is not None else forecast.ele_m
    temp = models.temp_c
    if paste_ele is not None and models.ele_m is not None:
        temp = lapse_adjust(temp, models.ele_m, paste_ele, lapse_c_per_km)
    hours = np.array([(t - start).total_seconds() for t in models.time])

    readings = []
    for row, reach in _race_rows(forecast, start, finish):
        x = (row.time - start).total_seconds()
        at = np.array([np.interp(x, hours, series, left=np.nan, right=np.nan)
                       for series in temp])
        at = at[np.isfinite(at)]
        sun = solar_day(row.time.date(), lat, lon, tz_hours)
        light = (sun.sunrise is not None and sun.sunset is not None
                 and sun.sunrise <= row.time <= sun.sunset)
        readings.append(Reading(
            time=row.time, paste_c=row.temp_c,
            low_c=float(at.min()) if at.size else math.nan,
            high_c=float(at.max()) if at.size else math.nan,
            models=int(at.size), light=light,
            tolerance_c=DAY_TOLERANCE_C if light else DARK_TOLERANCE_C,
            reach=reach,
        ))
    return CrossCheck(readings=tuple(readings), models=models,
                      paste_ele_m=paste_ele)


def models_url(lat: float, lon: float, ele_m: float | None, first: dt.date,
               last: dt.date, models: tuple[str, ...] = DEFAULT_MODELS) -> str:
    """Open-Meteo's hourly temperatures from `models` at a point, for the
    local days `first` to `last`. Without a height Open-Meteo reads its own
    terrain model at the point."""
    query = ["latitude={:.4f}".format(lat), "longitude={:.4f}".format(lon)]
    if ele_m is not None:
        query.append("elevation={:.0f}".format(ele_m))
    query += ["hourly=" + _TEMPERATURE, "models=" + ",".join(models),
              "timezone=auto", "start_date=" + first.isoformat(),
              "end_date=" + last.isoformat()]
    return FORECAST_API + "?" + "&".join(query)


def models_url_for(forecast: Forecast, start: dt.datetime, finish: dt.datetime,
                   *, lat: float, lon: float,
                   forecast_ele: float | None = None) -> str | None:
    """What to save to check this paste: the default models at the paste's
    own point and height, for the days of the readings the race reads.

    It is the paste being checked, so its point wins over the course's;
    `lat` and `lon` are used only when the paste gives none. None when the
    paste does not reach the race, because then there is nothing to check.
    """
    rows = [row for row, _ in _race_rows(forecast, start, finish)]
    if not rows:
        return None
    here = forecast.lat is not None and forecast.lon is not None
    return models_url(
        forecast.lat if here else lat, forecast.lon if here else lon,
        forecast_ele if forecast_ele is not None else forecast.ele_m,
        rows[0].time.date(), rows[-1].time.date())
