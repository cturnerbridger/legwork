"""Tests for sustained climb and descent detection."""
import datetime as dt

import numpy as np
import pytest

from legwork_ultra.climbs import DEFAULT_NOISE_M, Climb, find_climbs
from legwork_ultra.pacing import build_plan
from legwork_ultra.route import Route


def synthetic_route(profile, spacing_m=100.0):
    """Build a Route directly from an elevation profile, one point per step."""
    n = len(profile)
    dlat = spacing_m / 111_195.0
    lat = 46.0 + np.arange(n) * dlat
    lon = np.full(n, 10.0)
    return Route._build(lat, lon, np.array(profile, dtype=float), 1, "synthetic")


def ramp(start, end, n):
    """n steps of linear elevation change, excluding the starting point."""
    return list(np.linspace(start, end, n + 1))[1:]


class TestSingleFeatures:
    def test_a_pure_climb_is_found(self):
        route = synthetic_route([1000.0] + ramp(1000, 2000, 100))
        climbs = find_climbs(route)
        assert len(climbs) == 1
        assert climbs[0].is_climb
        assert climbs[0].gain == pytest.approx(1000, abs=20)

    def test_a_pure_descent_is_found_and_labelled(self):
        route = synthetic_route([2000.0] + ramp(2000, 1000, 100))
        climbs = find_climbs(route)
        assert len(climbs) == 1
        assert climbs[0].kind == "descent"
        assert not climbs[0].is_climb

    def test_gain_is_positive_for_descents_too(self):
        route = synthetic_route([2000.0] + ramp(2000, 1000, 100))
        assert find_climbs(route)[0].gain > 0

    def test_an_up_and_over_yields_a_climb_then_a_descent(self):
        route = synthetic_route(
            [1000.0] + ramp(1000, 2000, 100) + ramp(2000, 1000, 100)
        )
        climbs = find_climbs(route)
        assert [c.kind for c in climbs] == ["climb", "descent"]

    def test_features_are_returned_in_course_order(self, alpine_route):
        climbs = find_climbs(alpine_route)
        starts = [c.start_km for c in climbs]
        assert starts == sorted(starts)

    def test_a_feature_ends_where_the_next_one_begins_or_later(self, alpine_route):
        climbs = find_climbs(alpine_route)
        for a, b in zip(climbs, climbs[1:]):
            assert a.end_km <= b.start_km


class TestThresholds:
    def test_a_bump_below_the_minimum_gain_is_ignored(self):
        route = synthetic_route(
            [1000.0] + ramp(1000, 1100, 20) + ramp(1100, 1000, 20)
        )
        assert find_climbs(route, min_gain_m=150.0) == []

    def test_lowering_the_minimum_gain_admits_it(self):
        route = synthetic_route(
            [1000.0] + ramp(1000, 1100, 20) + ramp(1100, 1000, 20)
        )
        assert len(find_climbs(route, min_gain_m=50.0)) == 2

    def test_undulation_inside_a_climb_does_not_split_it(self):
        """A 10 m dip halfway up a 1,000 m climb is still one climb."""
        profile = (
            [1000.0]
            + ramp(1000, 1500, 50)
            + ramp(1500, 1490, 2)
            + ramp(1490, 2000, 50)
        )
        climbs = find_climbs(synthetic_route(profile), noise_m=25.0)
        assert len(climbs) == 1
        assert climbs[0].gain == pytest.approx(1000, abs=30)

    def test_a_dip_larger_than_the_noise_threshold_does_split_it(self):
        profile = (
            [1000.0]
            + ramp(1000, 1500, 50)
            + ramp(1500, 1200, 30)
            + ramp(1200, 2000, 80)
        )
        climbs = find_climbs(synthetic_route(profile), noise_m=25.0)
        assert [c.kind for c in climbs] == ["climb", "descent", "climb"]

    def test_a_monotonic_climb_is_insensitive_to_the_noise_threshold(self):
        route = synthetic_route([1000.0] + ramp(1000, 2000, 100))
        loose = find_climbs(route, noise_m=50.0)
        tight = find_climbs(route, noise_m=5.0)
        assert len(loose) == len(tight) == 1


class TestClimbGeometry:
    def test_length_is_the_span_along_the_course(self):
        c = Climb("climb", start_km=10.0, end_km=14.0, start_ele=1000,
                  end_ele=1800, gain=800)
        assert c.length_km == pytest.approx(4.0)

    def test_average_gradient_is_rise_over_run(self):
        c = Climb("climb", start_km=0.0, end_km=10.0, start_ele=1000,
                  end_ele=2000, gain=1000)
        assert c.avg_gradient == pytest.approx(0.10)

    def test_descent_gradient_is_negative(self):
        c = Climb("descent", start_km=0.0, end_km=10.0, start_ele=2000,
                  end_ele=1000, gain=1000)
        assert c.avg_gradient == pytest.approx(-0.10)

    def test_zero_length_does_not_divide_by_zero(self):
        c = Climb("climb", 5.0, 5.0, 1000, 1000, 0.0)
        assert c.avg_gradient == 0.0


class TestSegmentMapping:
    def test_a_climb_reports_the_hours_it_spans(self, alpine_route):
        plan = build_plan(alpine_route, 22.0, dt.datetime(2026, 9, 25, 8, 0))
        first = find_climbs(alpine_route)[0]
        hours = first.hours_touched(plan.segments)
        assert hours == list(range(hours[0], hours[-1] + 1))

    def test_every_climb_maps_to_at_least_one_hour(self, alpine_route):
        plan = build_plan(alpine_route, 22.0, dt.datetime(2026, 9, 25, 8, 0))
        for climb in find_climbs(alpine_route):
            assert climb.hours_touched(plan.segments)

    def test_the_opening_climb_starts_in_hour_one(self, alpine_route):
        plan = build_plan(alpine_route, 22.0, dt.datetime(2026, 9, 25, 8, 0))
        assert find_climbs(alpine_route)[0].hours_touched(plan.segments)[0] == 1


class TestAlpineCourse:
    """Regression locks on the synthetic alpine profile."""

    def test_the_course_has_five_major_climbs(self, alpine_route):
        """Four main mountain climbs, with the second split by a >25 m saddle."""
        climbs = [c for c in find_climbs(alpine_route) if c.is_climb]
        assert len(climbs) == 5

    def test_the_saddle_that_splits_the_second_climb_is_in_the_source_data(
        self, alpine_route, alpine_route_raw
    ):
        """Guards the saddle against being a smoothing artefact."""
        window = (alpine_route.dist >= 29_500) & (alpine_route.dist <= 30_500)

        smoothed_ele = alpine_route.ele[window]
        assert np.abs(smoothed_ele - alpine_route_raw.ele[window]).max() < 2.0

        drop = smoothed_ele.max() - smoothed_ele.min()
        assert drop > DEFAULT_NOISE_M

    def test_major_climbs_carry_most_of_the_vertical(self, alpine_route):
        climbs = find_climbs(alpine_route)
        gain = sum(c.gain for c in climbs if c.is_climb)
        assert gain / alpine_route.total_ascent > 0.75

    def test_no_feature_exceeds_the_courses_own_vertical(self, alpine_route):
        for c in find_climbs(alpine_route):
            assert c.gain <= alpine_route.total_ascent

    def test_the_race_opens_with_a_climb_of_over_a_thousand_metres(self, alpine_route):
        first = find_climbs(alpine_route)[0]
        assert first.is_climb
        assert first.start_km == pytest.approx(0.0, abs=0.5)
        assert first.gain > 1000

    def test_the_high_point_is_reached_on_a_climb(self, alpine_route):
        """The course tops out at ~2,689 m; some climb must end there."""
        tops = [c.end_ele for c in find_climbs(alpine_route) if c.is_climb]
        assert max(tops) == pytest.approx(alpine_route.ele.max(), abs=15)

    def test_every_feature_lies_within_the_course(self, alpine_route):
        length_km = alpine_route.total_distance / 1000.0
        for c in find_climbs(alpine_route):
            assert 0.0 <= c.start_km < c.end_km <= length_km + 1e-6

    def test_detection_is_not_sensitive_to_the_resample_interval(self, alpine_route):
        """A resolution choice, not a tuning knob."""
        at_25 = [c for c in find_climbs(alpine_route, interval_m=25.0) if c.is_climb]
        at_100 = [c for c in find_climbs(alpine_route, interval_m=100.0) if c.is_climb]
        assert abs(len(at_25) - len(at_100)) <= 1
        assert sum(c.gain for c in at_25) == pytest.approx(
            sum(c.gain for c in at_100), rel=0.10
        )
