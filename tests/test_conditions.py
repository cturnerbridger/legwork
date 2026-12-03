"""The course meets the forecast."""
from __future__ import annotations

import dataclasses
import datetime as dt

import numpy as np
import pytest

from legwork_ultra.conditions import course_weather
from legwork_ultra.crosscheck import which_way
from legwork_ultra.thermal import STANDARD_LAPSE_C_PER_KM


class TestAlongTheCourse:
    def test_every_eta_lies_inside_the_plan(self, alpine_weather, alpine_plan):
        assert alpine_weather.seconds[0] == pytest.approx(0.0)
        assert alpine_weather.seconds[-1] == pytest.approx(alpine_plan.total_seconds)
        assert np.all(np.diff(alpine_weather.seconds) >= 0)

    def test_the_samples_span_the_course(self, alpine_weather, alpine_route):
        assert alpine_weather.km[-1] == pytest.approx(alpine_route.dist[-1] / 1000.0)

    def test_the_forecast_elevation_comes_from_the_file(self, alpine_weather):
        assert alpine_weather.adjusted
        assert alpine_weather.forecast_ele_m == pytest.approx(1900.0)
        assert alpine_weather.lapse_c_per_km == STANDARD_LAPSE_C_PER_KM

    def test_air_is_the_forecast_carried_to_each_sample(self, alpine_weather):
        expected = (alpine_weather.forecast_c
                    - 6.5 * (alpine_weather.ele - 1900.0) / 1000.0)
        finite = np.isfinite(expected)
        assert np.allclose(alpine_weather.air_c[finite], expected[finite])

    def test_feels_like_is_never_warmer_than_the_air(self, alpine_weather):
        finite = np.isfinite(alpine_weather.air_c)
        assert np.all(alpine_weather.feels_c[finite]
                      <= alpine_weather.air_c[finite] + 1e-9)

    def test_the_distance_from_the_forecast_point_is_measured(
        self, alpine_weather
    ):
        near, far = alpine_weather.distance_km
        assert 14.0 < near < far < 17.0


class TestEachHour:
    def test_one_summary_per_segment(self, alpine_weather, alpine_plan):
        assert len(alpine_weather.hours) == len(alpine_plan.segments)

    def test_feels_min_is_at_most_air_min_is_at_most_air_max(
        self, alpine_weather
    ):
        for i, h in enumerate(alpine_weather.hours, start=1):
            assert h.feels_min_c <= h.air_min_c + 1e-9, i
            assert h.air_min_c <= h.air_max_c, i

    def test_above_never_sits_beside_a_level_the_hour_does_not_reach(
        self, alpine_weather, alpine_plan
    ):
        """The level shown is the one at the point furthest above it, so a row
        cannot say *above* next to a height higher than the course goes."""
        for seg, h in zip(alpine_plan.segments, alpine_weather.hours):
            inside = ((alpine_weather.seconds >= seg.start_seconds)
                      & (alpine_weather.seconds <= seg.end_seconds))
            if h.above:
                assert h.freezing_m < alpine_weather.ele[inside].max(), seg.index

    def test_the_first_hour_matches_the_forecast_window(self, alpine_weather):
        h = alpine_weather.hours[0]
        assert h.feels_min_c <= h.air_min_c <= h.air_max_c
        assert round(h.wind_kt) == 4 and round(h.gust_kt) == 11
        assert h.heading == "NNE"
        assert not h.above

    def test_the_morning_climb_is_above_the_freezing_level(self, alpine_weather):
        above = [h.above for h in alpine_weather.hours]
        assert any(above[1:8])
        assert not any(above[12:])

    def test_the_wind_is_read_at_the_middle_of_the_hour(self, alpine_weather):
        h = alpine_weather.hours[3]
        assert (round(h.wind_kt), round(h.gust_kt), h.heading) == (7, 15, "NE")
        assert h.freezing_m == pytest.approx(1500.0)


class TestColdest:
    def test_it_is_the_global_minimum(self, alpine_weather):
        c = alpine_weather.coldest
        assert c.feels_c == pytest.approx(float(np.nanmin(alpine_weather.feels_c)))

    def test_it_is_at_high_elevation_during_the_cold_midday_window(self, alpine_weather):
        c = alpine_weather.coldest
        assert c.ele_m > 2400.0
        assert c.clock.weekday() == 4 and 9 <= c.clock.hour < 15
        assert c.feels_c < c.air_c < 0.0

    def test_the_midday_cold_is_disputed_by_other_models(
        self, alpine_weather, alpine_check
    ):
        c = alpine_weather.coldest
        assert c.clock.weekday() == 4 and 9 <= c.clock.hour < 15
        doubt = alpine_check.disagreements_between(c.clock, c.clock)
        assert doubt
        assert which_way(doubt) == "warmer"


class TestWithoutAnElevation:
    def test_nothing_is_adjusted(self, alpine_plan, alpine_forecast):
        """Guessing a height would be a number nobody measured."""
        bare = dataclasses.replace(alpine_forecast, ele_m=None)
        w = course_weather(alpine_plan, bare, STANDARD_LAPSE_C_PER_KM)
        assert not w.adjusted
        assert w.forecast_ele_m is None
        assert np.array_equal(w.air_c, w.forecast_c, equal_nan=True)

    def test_the_command_line_can_supply_one(self, alpine_plan, alpine_forecast):
        bare = dataclasses.replace(alpine_forecast, ele_m=None)
        w = course_weather(alpine_plan, bare, STANDARD_LAPSE_C_PER_KM,
                           forecast_ele=2500.0)
        assert w.adjusted
        assert w.forecast_ele_m == 2500.0

    def test_an_override_beats_the_file(self, alpine_plan, alpine_forecast):
        base = course_weather(alpine_plan, alpine_forecast, STANDARD_LAPSE_C_PER_KM)
        w = course_weather(alpine_plan, alpine_forecast, STANDARD_LAPSE_C_PER_KM,
                           forecast_ele=2500.0)
        assert w.forecast_ele_m == 2500.0
        # Raising the forecast point from 1900 m to 2500 m warms the carried
        # course temperature by 0.6 * 6.5 = 3.9 C.
        assert w.coldest.air_c == pytest.approx(base.coldest.air_c + 3.9, abs=0.05)


class TestTheLapseRateIsBounded:
    @pytest.mark.parametrize("rate", [-0.1, 9.9, 12.0])
    def test_a_rate_outside_the_physical_range_is_refused(
        self, alpine_plan, alpine_forecast, rate
    ):
        with pytest.raises(ValueError, match="lapse rate"):
            course_weather(alpine_plan, alpine_forecast, rate)

    @pytest.mark.parametrize("rate", [0.0, 9.8])
    def test_the_ends_of_the_range_are_accepted(
        self, alpine_plan, alpine_forecast, rate
    ):
        assert course_weather(alpine_plan, alpine_forecast, rate).adjusted


class TestAForecastThatStartsLate:
    def test_the_hours_it_misses_are_unknown_not_invented(
        self, alpine_plan, alpine_forecast
    ):
        """A forecast that begins at 15h reaches none of the first seven
        hours. They come back NaN, and `coldest` looks only where it reaches."""
        late = dataclasses.replace(alpine_forecast, rows=tuple(
            r for r in alpine_forecast.rows
            if r.time >= dt.datetime(2026, 9, 25, 15)))
        w = course_weather(alpine_plan, late, STANDARD_LAPSE_C_PER_KM)
        missing = [h for h in w.hours if np.isnan(h.feels_min_c)]
        assert len(missing) == 7
        assert all(h.heading is None for h in missing)
        assert w.coldest.clock >= dt.datetime(2026, 9, 25, 15)

    def test_a_forecast_that_misses_the_race_has_no_coldest_point(
        self, alpine_plan, alpine_forecast
    ):
        gone = dataclasses.replace(alpine_forecast, rows=alpine_forecast.rows[-2:])
        assert course_weather(alpine_plan, gone,
                              STANDARD_LAPSE_C_PER_KM).coldest is None
