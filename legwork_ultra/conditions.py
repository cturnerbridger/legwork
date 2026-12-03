"""The course meets the forecast: how cold it is where you are, when you are there.

Every point on the route's 100 m resample gets an arrival time from the plan,
the forecast at that time, an air temperature carried to its own elevation, and
a feels-like. Each hour of the plan then summarises the points inside it. The
report receives the result and does no physics, as it receives a `Plan` and
does no pacing.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np

from .pacing import Plan
from .route import haversine
from .thermal import (DRY_ADIABATIC_C_PER_KM, KT_TO_KMH, feels_like_c,
                     lapse_adjust)
from .weather import Cloud, Forecast, interpolate


@dataclass(frozen=True)
class HourWeather:
    """One hour of the plan, summarised for the table. NaN where unknown."""
    air_min_c: float
    air_max_c: float
    feels_min_c: float
    wind_kt: float
    gust_kt: float
    heading: str | None
    freezing_m: float
    above: bool


@dataclass(frozen=True)
class Coldest:
    """The single coldest feels-like point on the course."""
    km: float
    ele_m: float
    clock: dt.datetime
    feels_c: float
    air_c: float


@dataclass(frozen=True)
class CourseWeather:
    """Per-sample arrays along the course, and one `HourWeather` per segment.

    `adjusted` is False when neither the file nor the command line gave the
    forecast point's elevation: then `air_c` is the forecast's own temperature,
    because guessing a height would be a number nobody measured.
    """
    forecast: Forecast
    start_time: dt.datetime
    km: np.ndarray
    seconds: np.ndarray
    ele: np.ndarray
    forecast_c: np.ndarray
    air_c: np.ndarray
    feels_c: np.ndarray
    wind_kmh: np.ndarray
    gust_kmh: np.ndarray
    freezing_m: np.ndarray
    heading: tuple[str | None, ...]
    cloud_pct: tuple[Cloud | None, ...]
    adjusted: bool
    forecast_ele_m: float | None
    lapse_c_per_km: float
    distance_km: tuple[float, float] | None
    hours: tuple[HourWeather, ...]

    @property
    def coldest(self) -> Coldest | None:
        """The global minimum of `feels_c`, or None if the forecast reaches
        no point of the course at all."""
        if not np.isfinite(self.feels_c).any():
            return None
        k = int(np.nanargmin(self.feels_c))
        return Coldest(
            km=float(self.km[k]), ele_m=float(self.ele[k]),
            clock=self.start_time + dt.timedelta(seconds=float(self.seconds[k])),
            feels_c=float(self.feels_c[k]), air_c=float(self.air_c[k]),
        )


def _nan_or(fn, values: np.ndarray) -> float:
    """`fn` over the finite values, NaN when there are none."""
    finite = values[np.isfinite(values)]
    return float(fn(finite)) if finite.size else float("nan")


def course_weather(plan: Plan, forecast: Forecast,
                   lapse_c_per_km: float,
                   forecast_ele: float | None = None) -> CourseWeather:
    """Carry `forecast` along the course at the plan's arrival times.

    `forecast_ele`, when given, overrides the elevation in the file's location
    line. `lapse_c_per_km` is refused outside 0 to the dry adiabatic rate.
    """
    if not 0.0 <= lapse_c_per_km <= DRY_ADIABATIC_C_PER_KM:
        raise ValueError(
            "lapse rate {} C/km is outside 0 to {}".format(
                lapse_c_per_km, DRY_ADIABATIC_C_PER_KM))

    route = plan.route
    samples = route.resample()
    seconds = np.interp(samples.dist, route.dist, plan.cumulative_seconds)
    at = interpolate(forecast, plan.start_time, seconds)

    ele_used = forecast_ele if forecast_ele is not None else forecast.ele_m
    adjusted = ele_used is not None
    air = (lapse_adjust(at.temp_c, ele_used, samples.ele, lapse_c_per_km)
           if adjusted else at.temp_c.copy())
    wind = at.wind_kt * KT_TO_KMH
    feels = feels_like_c(air, wind)

    distance = None
    if forecast.lat is not None and forecast.lon is not None:
        d = haversine(samples.lat, samples.lon, forecast.lat, forecast.lon)
        distance = (float(np.min(d)) / 1000.0, float(np.max(d)) / 1000.0)

    hours = []
    for seg in plan.segments:
        inside = (seconds >= seg.start_seconds) & (seconds <= seg.end_seconds)
        mid = (seg.start_seconds + seg.end_seconds) / 2.0
        if not inside.any():
            inside[int(np.argmin(np.abs(seconds - mid)))] = True
        over = samples.ele[inside] - at.freezing_m[inside]
        if np.isfinite(over).any():
            k = int(np.nanargmax(over))
            freezing, above = float(at.freezing_m[inside][k]), bool(over[k] > 0)
        else:
            freezing, above = float("nan"), False
        noon = interpolate(forecast, plan.start_time, [mid])
        hours.append(HourWeather(
            air_min_c=_nan_or(np.min, air[inside]),
            air_max_c=_nan_or(np.max, air[inside]),
            feels_min_c=_nan_or(np.min, feels[inside]),
            wind_kt=float(noon.wind_kt[0]),
            gust_kt=float(noon.gust_kt[0]),
            heading=noon.heading[0],
            freezing_m=freezing,
            above=above,
        ))

    return CourseWeather(
        forecast=forecast, start_time=plan.start_time,
        km=samples.dist / 1000.0, seconds=seconds, ele=samples.ele,
        forecast_c=at.temp_c, air_c=air, feels_c=feels,
        wind_kmh=wind, gust_kmh=at.gust_kt * KT_TO_KMH,
        freezing_m=at.freezing_m, heading=at.heading, cloud_pct=at.cloud_pct,
        adjusted=adjusted, forecast_ele_m=ele_used,
        lapse_c_per_km=lapse_c_per_km, distance_km=distance,
        hours=tuple(hours),
    )
