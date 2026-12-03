"""Solar calculations, checked against published times for known places."""
import datetime as dt

import pytest

from legwork_ultra.solar import (
    DEFAULT_TZ_HOURS,
    SolarDay,
    dark_fraction,
    darkness_intervals,
    julian_day,
    solar_day,
)

# Synthetic alpine reference coordinates (UTC+2 in late September).
RACE_LAT, RACE_LON = 46.20, 7.50
RACE_TZ = 2.0
RACE_START = dt.datetime(2026, 9, 25, 8, 0)


class TestJulianDay:
    def test_j2000_epoch(self):
        # 2000-01-01 12:00 UT is JD 2451545.0, so midnight is half a day less.
        assert julian_day(dt.date(2000, 1, 1)) == pytest.approx(2451544.5)

    def test_advances_by_one_per_day(self):
        a = julian_day(dt.date(2026, 3, 14))
        b = julian_day(dt.date(2026, 3, 15))
        assert b - a == pytest.approx(1.0)

    def test_handles_the_january_february_rollback(self):
        # January and February count as months 13 and 14 of the prior year.
        jan = julian_day(dt.date(2026, 1, 31))
        feb = julian_day(dt.date(2026, 2, 1))
        assert feb - jan == pytest.approx(1.0)


class TestAgainstPublishedTimes:
    """Within two minutes of published almanac times is ample here."""

    def test_london_midsummer(self):
        day = solar_day(dt.date(2026, 6, 21), 51.4778, -0.0015, tz_hours=1.0)
        assert day.sunrise.strftime("%H:%M") in ("04:42", "04:43", "04:44")
        assert day.sunset.strftime("%H:%M") in ("21:19", "21:20", "21:21")

    def test_equinox_at_the_equator_is_about_twelve_hours(self):
        day = solar_day(dt.date(2026, 3, 20), 0.0, 0.0, tz_hours=0.0)
        # Slightly over 12 h: refraction and the sun's disc both add light.
        assert 12.0 < day.daylight_hours < 12.3

    def test_southern_hemisphere_seasons_are_inverted(self):
        june = solar_day(dt.date(2026, 6, 21), -33.87, 151.21, tz_hours=10.0)
        december = solar_day(dt.date(2026, 12, 21), -33.87, 151.21, tz_hours=11.0)
        assert june.daylight_hours < december.daylight_hours


class TestPolarCases:
    def test_midnight_sun_has_no_sunrise(self):
        day = solar_day(dt.date(2026, 6, 21), 78.0, 15.0, tz_hours=2.0)
        assert day.sunrise is None and day.sunset is None

    def test_polar_night_has_no_sunrise(self):
        day = solar_day(dt.date(2026, 12, 21), 78.0, 15.0, tz_hours=1.0)
        assert day.sunrise is None

    def test_daylight_hours_is_zero_rather_than_raising(self):
        day = solar_day(dt.date(2026, 6, 21), 78.0, 15.0, tz_hours=2.0)
        assert day.daylight_hours == 0.0

    def test_is_dark_does_not_raise_without_twilight(self):
        day = solar_day(dt.date(2026, 6, 21), 78.0, 15.0, tz_hours=2.0)
        assert day.is_dark(dt.datetime(2026, 6, 21, 3, 0)) is False


class TestOrdering:
    def test_dawn_precedes_sunrise_precedes_sunset_precedes_dusk(self):
        day = solar_day(dt.date(2026, 9, 25), RACE_LAT, RACE_LON, RACE_TZ)
        assert day.dawn < day.sunrise < day.sunset < day.dusk

    def test_civil_twilight_is_about_half_an_hour_at_this_latitude(self):
        day = solar_day(dt.date(2026, 9, 25), RACE_LAT, RACE_LON, RACE_TZ)
        minutes = (day.sunrise - day.dawn).total_seconds() / 60.0
        assert 25 < minutes < 40

    def test_is_dark_before_dawn_and_after_dusk(self):
        day = solar_day(dt.date(2026, 9, 25), RACE_LAT, RACE_LON, RACE_TZ)
        assert day.is_dark(day.dawn - dt.timedelta(minutes=1))
        assert day.is_dark(day.dusk + dt.timedelta(minutes=1))
        assert not day.is_dark(day.sunrise + dt.timedelta(hours=3))


class TestRaceDay:
    def test_near_equinox_the_day_is_about_twelve_hours(self):
        day = solar_day(dt.date(2026, 9, 25), RACE_LAT, RACE_LON, RACE_TZ)
        assert 11.8 < day.daylight_hours < 12.3

    def test_the_race_starts_in_daylight(self):
        day = solar_day(RACE_START.date(), RACE_LAT, RACE_LON, RACE_TZ)
        assert not day.is_dark(RACE_START)

    def test_a_twenty_two_hour_race_finishes_before_dawn(self):
        finish = RACE_START + dt.timedelta(hours=22)
        next_day = solar_day(finish.date(), RACE_LAT, RACE_LON, RACE_TZ)
        assert finish < next_day.dawn


class TestDarknessIntervals:
    def test_the_race_window_contains_one_night(self):
        end = RACE_START + dt.timedelta(hours=22)
        intervals = darkness_intervals(RACE_START, end, RACE_LAT, RACE_LON, RACE_TZ)
        assert len(intervals) == 1

    def test_roughly_ten_hours_of_the_race_are_dark(self):
        end = RACE_START + dt.timedelta(hours=22)
        intervals = darkness_intervals(RACE_START, end, RACE_LAT, RACE_LON, RACE_TZ)
        hours = sum((b - a).total_seconds() / 3600 for a, b in intervals)
        assert 9.5 < hours < 11.0

    def test_intervals_are_clipped_to_the_window(self):
        end = RACE_START + dt.timedelta(hours=22)
        intervals = darkness_intervals(RACE_START, end, RACE_LAT, RACE_LON, RACE_TZ)
        for a, b in intervals:
            assert RACE_START <= a < b <= end

    def test_a_daylight_only_window_has_no_darkness(self):
        start = dt.datetime(2026, 9, 25, 9, 0)
        intervals = darkness_intervals(
            start, start + dt.timedelta(hours=4), RACE_LAT, RACE_LON, RACE_TZ
        )
        assert intervals == []

    def test_a_multi_day_window_yields_one_night_per_night(self):
        start = dt.datetime(2026, 9, 25, 8, 0)
        intervals = darkness_intervals(
            start, start + dt.timedelta(days=3), RACE_LAT, RACE_LON, RACE_TZ
        )
        assert len(intervals) == 3


class TestDarkFraction:
    def test_a_fully_dark_segment_is_one(self):
        intervals = [(dt.datetime(2026, 9, 25, 20), dt.datetime(2026, 9, 26, 6))]
        frac = dark_fraction(
            dt.datetime(2026, 9, 25, 21), dt.datetime(2026, 9, 25, 22), intervals
        )
        assert frac == pytest.approx(1.0)

    def test_a_fully_lit_segment_is_zero(self):
        intervals = [(dt.datetime(2026, 9, 25, 20), dt.datetime(2026, 9, 26, 6))]
        frac = dark_fraction(
            dt.datetime(2026, 9, 25, 10), dt.datetime(2026, 9, 25, 11), intervals
        )
        assert frac == 0.0

    def test_a_segment_straddling_dusk_is_partial(self):
        intervals = [(dt.datetime(2026, 9, 25, 20), dt.datetime(2026, 9, 26, 6))]
        frac = dark_fraction(
            dt.datetime(2026, 9, 25, 19, 30),
            dt.datetime(2026, 9, 25, 20, 30),
            intervals,
        )
        assert frac == pytest.approx(0.5)

    def test_never_exceeds_one_when_intervals_overlap(self):
        intervals = [
            (dt.datetime(2026, 9, 25, 20), dt.datetime(2026, 9, 26, 6)),
            (dt.datetime(2026, 9, 25, 21), dt.datetime(2026, 9, 26, 5)),
        ]
        frac = dark_fraction(
            dt.datetime(2026, 9, 25, 22), dt.datetime(2026, 9, 25, 23), intervals
        )
        assert frac == pytest.approx(1.0)

    def test_a_zero_length_segment_is_zero(self):
        now = dt.datetime(2026, 9, 25, 22)
        assert dark_fraction(now, now, [(now, now + dt.timedelta(hours=1))]) == 0.0


class TestTimezone:
    def test_the_default_offset_is_utc(self):
        assert DEFAULT_TZ_HOURS == 0.0

    def test_shifting_the_offset_shifts_the_clock_by_the_same_amount(self):
        a = solar_day(dt.date(2026, 9, 25), RACE_LAT, RACE_LON, tz_hours=2.0)
        b = solar_day(dt.date(2026, 9, 25), RACE_LAT, RACE_LON, tz_hours=1.0)
        shift = (a.sunrise - b.sunrise).total_seconds() / 3600.0
        assert shift == pytest.approx(1.0, abs=0.01)
