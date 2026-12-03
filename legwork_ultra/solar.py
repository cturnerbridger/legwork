"""Sunrise, sunset and twilight for the course.

A 22-hour race starting at 08:00 spends roughly half its duration in the dark.
Knowing *which* half -- and which climbs fall in it -- is a planning decision,
not a detail.

Implements the NOAA solar position algorithm. No new dependency: the
alternatives (astral, suntime, pvlib) all pull in more than this needs.
Accuracy is around a minute, which is far finer than the plan's resolution.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass

#: Solar zenith at sunrise/sunset: 90 degrees plus refraction and the sun's
#: apparent radius.
ZENITH_OFFICIAL = 90.833

#: Solar zenith at civil twilight. Between this and official sunset there is
#: still enough light to move without a head torch.
ZENITH_CIVIL = 96.0

#: Default UTC offset when none is given (0.0 = UTC).
DEFAULT_TZ_HOURS = 0.0


def julian_day(date: dt.date) -> float:
    """Julian Day Number at 00:00 UT on `date`."""
    y, m, d = date.year, date.month, date.day
    if m <= 2:
        y, m = y - 1, m + 12
    a = y // 100
    b = 2 - a + a // 4
    return (
        math.floor(365.25 * (y + 4716))
        + math.floor(30.6001 * (m + 1))
        + d
        + b
        - 1524.5
    )


@dataclass(frozen=True)
class SolarDay:
    """Light and dark for one calendar day at one place.

    All times are naive local, on the given UTC offset.

    Attributes:
        date: The local date.
        sunrise, sunset: Official sunrise and sunset, or None above the
            Arctic/Antarctic circles where the sun may not cross the horizon.
        dawn, dusk: Start and end of civil twilight.
    """

    date: dt.date
    sunrise: dt.datetime | None
    sunset: dt.datetime | None
    dawn: dt.datetime | None
    dusk: dt.datetime | None

    @property
    def daylight_hours(self) -> float:
        if self.sunrise is None or self.sunset is None:
            return 0.0
        return (self.sunset - self.sunrise).total_seconds() / 3600.0

    def is_dark(self, when: dt.datetime) -> bool:
        """True when a head torch is needed -- outside civil twilight."""
        if self.dawn is None or self.dusk is None:
            return False
        return when < self.dawn or when > self.dusk


def _solar_terms(jd: float) -> tuple[float, float, float]:
    """Declination (deg), equation of time (minutes), mean longitude (deg)."""
    t = (jd - 2451545.0) / 36525.0

    mean_long = (280.46646 + t * (36000.76983 + t * 0.0003032)) % 360.0
    mean_anom = 357.52911 + t * (35999.05029 - 0.0001537 * t)
    eccentricity = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)

    m_rad = math.radians(mean_anom)
    centre = (
        math.sin(m_rad) * (1.914602 - t * (0.004817 + 0.000014 * t))
        + math.sin(2 * m_rad) * (0.019993 - 0.000101 * t)
        + math.sin(3 * m_rad) * 0.000289
    )

    true_long = mean_long + centre
    omega = math.radians(125.04 - 1934.136 * t)
    app_long = true_long - 0.00569 - 0.00478 * math.sin(omega)

    obliq_mean = 23.0 + (
        26.0 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60.0
    ) / 60.0
    obliq = math.radians(obliq_mean + 0.00256 * math.cos(omega))

    declination = math.degrees(
        math.asin(math.sin(obliq) * math.sin(math.radians(app_long)))
    )

    var_y = math.tan(obliq / 2.0) ** 2
    l_rad = math.radians(mean_long)
    eq_time = 4.0 * math.degrees(
        var_y * math.sin(2 * l_rad)
        - 2 * eccentricity * math.sin(m_rad)
        + 4 * eccentricity * var_y * math.sin(m_rad) * math.cos(2 * l_rad)
        - 0.5 * var_y**2 * math.sin(4 * l_rad)
        - 1.25 * eccentricity**2 * math.sin(2 * m_rad)
    )
    return declination, eq_time, mean_long


def _event_times(
    date: dt.date, lat: float, lon: float, tz_hours: float, zenith: float
) -> tuple[dt.datetime | None, dt.datetime | None]:
    """Morning and evening crossings of a given solar zenith, local time."""
    # Evaluate at local solar noon rather than midnight; the terms drift
    # slightly across a day and noon is the centre of the events we want.
    jd = julian_day(date) + 0.5 - tz_hours / 24.0
    declination, eq_time, _ = _solar_terms(jd)

    lat_rad = math.radians(lat)
    dec_rad = math.radians(declination)

    cos_ha = math.cos(math.radians(zenith)) / (
        math.cos(lat_rad) * math.cos(dec_rad)
    ) - math.tan(lat_rad) * math.tan(dec_rad)

    if not -1.0 <= cos_ha <= 1.0:
        # Polar day or polar night: the sun never reaches this zenith.
        return None, None

    hour_angle = math.degrees(math.acos(cos_ha))
    noon_minutes = 720.0 - 4.0 * lon - eq_time + tz_hours * 60.0

    midnight = dt.datetime.combine(date, dt.time())
    rise = midnight + dt.timedelta(minutes=noon_minutes - 4.0 * hour_angle)
    set_ = midnight + dt.timedelta(minutes=noon_minutes + 4.0 * hour_angle)
    return rise, set_


def solar_day(
    date: dt.date,
    lat: float,
    lon: float,
    tz_hours: float = DEFAULT_TZ_HOURS,
) -> SolarDay:
    """Sunrise, sunset and civil twilight for one day at one place.

    Args:
        date: Local date.
        lat: Latitude, degrees north.
        lon: Longitude, degrees east.
        tz_hours: UTC offset in hours. Defaults to UTC (0.0).
    """
    sunrise, sunset = _event_times(date, lat, lon, tz_hours, ZENITH_OFFICIAL)
    dawn, dusk = _event_times(date, lat, lon, tz_hours, ZENITH_CIVIL)
    return SolarDay(
        date=date, sunrise=sunrise, sunset=sunset, dawn=dawn, dusk=dusk
    )


def darkness_intervals(
    start: dt.datetime,
    end: dt.datetime,
    lat: float,
    lon: float,
    tz_hours: float = DEFAULT_TZ_HOURS,
) -> list[tuple[dt.datetime, dt.datetime]]:
    """Periods of darkness between `start` and `end`, clipped to that window.

    Darkness means outside civil twilight -- head-torch time. Walks every day
    the race touches, so a race running past midnight is handled.

    Returns:
        (from, to) pairs in chronological order.
    """
    days = []
    day = start.date() - dt.timedelta(days=1)
    while day <= end.date() + dt.timedelta(days=1):
        days.append(solar_day(day, lat, lon, tz_hours))
        day += dt.timedelta(days=1)

    intervals = []
    for today, tomorrow in zip(days, days[1:]):
        if today.dusk is None or tomorrow.dawn is None:
            continue
        night_start = max(today.dusk, start)
        night_end = min(tomorrow.dawn, end)
        if night_start < night_end:
            intervals.append((night_start, night_end))

    # A race starting before dawn begins in darkness; that night's dusk belongs
    # to the previous day, which the loop above already covers.
    return intervals


def dark_fraction(
    seg_start: dt.datetime,
    seg_end: dt.datetime,
    intervals: list[tuple[dt.datetime, dt.datetime]],
) -> float:
    """Fraction of a segment spent in darkness, 0 to 1."""
    span = (seg_end - seg_start).total_seconds()
    if span <= 0:
        return 0.0
    dark = 0.0
    for a, b in intervals:
        overlap = min(seg_end, b) - max(seg_start, a)
        dark += max(0.0, overlap.total_seconds())
    return min(1.0, dark / span)
