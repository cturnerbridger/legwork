"""Tests for the Jones-Ross pacing model and hour segmentation."""
import datetime as dt

import numpy as np
import pytest

from legwork_ultra.pacing import (
    MEASURED_SLOWDOWN,
    MOUNTAIN_RUNNER,
    FatigueCurve,
    JonesRoss,
    build_plan,
    tobler_kmh,
)
from legwork_ultra.route import Route

RACE_START = dt.datetime(2026, 9, 25, 8, 0)


def synthetic_route(profile, spacing_m=100.0):
    """Build a Route directly from an elevation profile, one point per step."""
    n = len(profile)
    # 0.001 degrees of latitude is ~111.2 m; scale to the spacing we want.
    dlat = spacing_m / 111_195.0
    lat = 46.0 + np.arange(n) * dlat
    lon = np.full(n, 10.0)
    return Route._build(lat, lon, np.array(profile, dtype=float), 1, "synthetic")


class TestJonesRoss:
    def test_flat_distance_term(self):
        """5 km at 5 km/h is one hour, with no vertical."""
        m = JonesRoss(flat_kmh=5.0, climb_mh=600.0, descent_mh=1200.0)
        assert m.leg_seconds(5000, 0, 0) == pytest.approx(3600)

    def test_ascent_adds_its_own_term(self):
        """600 m of climb at 600 m/h adds exactly one hour."""
        m = JonesRoss(flat_kmh=5.0, climb_mh=600.0, descent_mh=1200.0)
        assert m.leg_seconds(0, 600, 0) == pytest.approx(3600)

    def test_descent_is_a_separate_term_not_free(self):
        """The whole point of Jones-Ross over Naismith: descent costs time."""
        m = JonesRoss(flat_kmh=5.0, climb_mh=600.0, descent_mh=1200.0)
        assert m.leg_seconds(0, 0, 1200) == pytest.approx(3600)

    def test_terms_are_additive(self):
        m = JonesRoss(flat_kmh=5.0, climb_mh=600.0, descent_mh=1200.0)
        assert m.leg_seconds(5000, 600, 1200) == pytest.approx(3 * 3600)

    def test_scaling_scales_every_rate_together(self):
        m = JonesRoss(10.0, 900.0, 1800.0).scaled(0.5)
        assert (m.flat_kmh, m.climb_mh, m.descent_mh) == (5.0, 450.0, 900.0)

    def test_scaling_scales_time_inversely(self):
        base = JonesRoss(10.0, 900.0, 1800.0)
        assert base.scaled(0.5).leg_seconds(5000, 600, 600) == pytest.approx(
            2 * base.leg_seconds(5000, 600, 600)
        )

    def test_rejects_non_positive_rates(self):
        with pytest.raises(ValueError):
            JonesRoss(0.0, 600.0, 1200.0)

    def test_mountain_runner_descends_about_twice_as_fast_as_it_climbs(self):
        """The one published ratio we have from Jones-Ross."""
        assert MOUNTAIN_RUNNER.descent_mh / MOUNTAIN_RUNNER.climb_mh == pytest.approx(
            2.0, rel=0.05
        )


class TestTobler:
    def test_flat_speed_is_about_five_kmh(self):
        assert tobler_kmh(np.array([0.0]))[0] == pytest.approx(5.04, rel=0.01)

    def test_peaks_slightly_downhill(self):
        """Tobler's signature: fastest at -5%, not at 0%."""
        g = np.linspace(-0.3, 0.3, 601)
        assert g[np.argmax(tobler_kmh(g))] == pytest.approx(-0.05, abs=0.01)

    def test_steep_ground_is_slower_than_flat(self):
        speeds = tobler_kmh(np.array([0.0, 0.3, 0.6]))
        assert speeds[0] > speeds[1] > speeds[2]


class TestFatigueCurve:
    @pytest.mark.parametrize("slowdown", [0.0, 0.1, 0.27, 0.5, 1.0, 3.0])
    def test_the_finish_takes_exactly_the_stated_share_longer_than_the_start(
        self, slowdown
    ):
        """The setting means one thing: how much longer the same ground takes
        at the finish than at the start. Speed is the inverse of time, so the
        ratio of the two ends of the curve is 1 + slowdown at any setting."""
        f = FatigueCurve(slowdown)
        assert f.start / f.end == pytest.approx(1.0 + slowdown, rel=1e-12)

    @pytest.mark.parametrize("slowdown", [0.0, 0.1, 0.27, 0.5, 1.0, 3.0])
    def test_it_averages_to_one_whatever_the_setting(self, slowdown):
        """Fatigue redistributes effort; it must not change the total. The mean
        of a straight line is the mean of its ends."""
        f = FatigueCurve(slowdown)
        mean = np.mean(f.speed_factor(np.linspace(0, 1, 1001)))
        assert mean == pytest.approx(1.0, abs=1e-12)

    def test_three_elevenths_is_the_curve_this_replaced(self):
        """1.12 falling to 0.88 was the old curve. It is the 27.27% point on
        this line, not a different model."""
        f = FatigueCurve(3 / 11)
        assert f.start == pytest.approx(1.12)
        assert f.end == pytest.approx(0.88)

    def test_the_default_is_27_percent(self):
        assert FatigueCurve().slowdown == 0.27

    def test_the_default_sits_inside_what_the_studies_measured(self):
        """The report says "sits inside" of the default, so it has to."""
        low, high = MEASURED_SLOWDOWN
        assert low < FatigueCurve().slowdown < high

    def test_starts_fast_and_ends_slow(self):
        f = FatigueCurve()
        assert f.speed_factor(np.array([0.0]))[0] > f.speed_factor(np.array([1.0]))[0]

    def test_zero_turns_it_off(self):
        f = FatigueCurve(0.0)
        assert np.allclose(f.speed_factor(np.linspace(0, 1, 11)), 1.0)

    @pytest.mark.parametrize(
        "bad", [-0.01, -1.0, -2.0, float("nan"), float("inf"), float("-inf")]
    )
    def test_a_slowdown_it_cannot_compute_is_refused(self, bad):
        """Below zero the setting would be a speed-up, which is a different
        claim. At -1 the speed at the gun is zero and below it time runs
        backwards. NaN and infinity have no curve at all."""
        with pytest.raises(ValueError):
            FatigueCurve(bad)

    def test_there_is_no_upper_bound_in_the_engine(self):
        """300% is a strange plan but a computable one. The engine refuses only
        what it cannot compute; the typo guard belongs to the command line."""
        assert FatigueCurve(3.0).start > FatigueCurve(3.0).end > 0


class _Scaled:
    """A curve with the default's shape at a different overall size."""

    def __init__(self, curve, k):
        self.curve, self.k = curve, k

    def speed_factor(self, fraction):
        return self.k * self.curve.speed_factor(fraction)


class TestOnlyTheRatioSurvivesCalibration:
    def test_multiplying_the_curve_by_a_constant_changes_nothing(self, alpine_route):
        """The target sets the scale and absorbs any constant in the curve.
        That is why one number is enough: of the curve's two ends, only their
        ratio can reach the plan."""
        a = build_plan(alpine_route, target_hours=22, start_time=RACE_START,
                       fatigue=FatigueCurve())
        b = build_plan(alpine_route, target_hours=22, start_time=RACE_START,
                       fatigue=_Scaled(FatigueCurve(), 3.7))
        assert np.allclose([s.end_km for s in b.segments],
                           [s.end_km for s in a.segments], atol=1e-9)
        assert np.allclose(b.tobler_km_at_hour, a.tobler_km_at_hour, atol=1e-9)


class TestPlanCalibration:
    def test_total_time_hits_the_target_exactly(self, alpine_route):
        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START)
        assert plan.total_seconds == pytest.approx(22 * 3600, abs=1.0)

    def test_calibration_holds_for_other_targets(self, alpine_route):
        for hours in (18, 22, 26, 30):
            plan = build_plan(alpine_route, target_hours=hours, start_time=RACE_START)
            assert plan.total_seconds == pytest.approx(hours * 3600, abs=1.0)

    def test_calibrated_model_keeps_the_reference_ratios(self, alpine_route):
        """The target sets the scale; the model keeps the shape."""
        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START)
        cal, ref = plan.model, MOUNTAIN_RUNNER
        assert cal.climb_mh / cal.flat_kmh == pytest.approx(
            ref.climb_mh / ref.flat_kmh, rel=1e-6
        )
        assert cal.descent_mh / cal.climb_mh == pytest.approx(
            ref.descent_mh / ref.climb_mh, rel=1e-6
        )

    def test_slower_target_yields_a_slower_calibrated_model(self, alpine_route):
        fast = build_plan(alpine_route, target_hours=18, start_time=RACE_START)
        slow = build_plan(alpine_route, target_hours=28, start_time=RACE_START)
        assert slow.model.climb_mh < fast.model.climb_mh


class TestSegmentation:
    def test_a_22_hour_target_yields_22_segments(self, alpine_route):
        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START)
        assert len(plan.segments) == 22

    def test_every_segment_is_one_hour_long(self, alpine_route):
        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START)
        for seg in plan.segments:
            assert seg.duration_seconds == pytest.approx(3600, abs=1.0)

    def test_segments_are_contiguous_and_cover_the_whole_course(self, alpine_route):
        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START)
        assert plan.segments[0].start_km == pytest.approx(0.0)
        assert plan.segments[-1].end_km == pytest.approx(
            alpine_route.total_distance / 1000, abs=0.01
        )
        for a, b in zip(plan.segments, plan.segments[1:]):
            assert a.end_km == pytest.approx(b.start_km)

    def test_segment_distances_sum_to_course_length(self, alpine_route):
        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START)
        total = sum(s.distance_km for s in plan.segments)
        assert total == pytest.approx(alpine_route.total_distance / 1000, abs=0.01)

    def test_segment_climb_sums_to_course_ascent(self, alpine_route):
        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START)
        total = sum(s.ascent for s in plan.segments)
        assert total == pytest.approx(alpine_route.total_ascent, rel=0.01)

    def test_clock_times_advance_by_an_hour(self, alpine_route):
        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START)
        assert plan.segments[0].start_clock == RACE_START
        assert plan.segments[0].end_clock == RACE_START + dt.timedelta(hours=1)
        assert plan.segments[-1].end_clock == RACE_START + dt.timedelta(hours=22)

    def test_segments_are_numbered_from_one(self, alpine_route):
        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START)
        assert [s.index for s in plan.segments] == list(range(1, 23))

    def test_a_fractional_target_leaves_a_short_final_segment(self, alpine_route):
        plan = build_plan(alpine_route, target_hours=22.5, start_time=RACE_START)
        assert len(plan.segments) == 23
        assert plan.segments[-1].duration_seconds == pytest.approx(1800, abs=1.0)


class TestPacingBehaviour:
    """The model has to behave like the terrain, or it is worthless."""

    def test_climbing_segments_cover_less_ground_than_descending_ones(self, alpine_route):
        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START)
        climbiest = max(plan.segments, key=lambda s: s.ascent - s.descent)
        descendiest = max(plan.segments, key=lambda s: s.descent - s.ascent)
        assert climbiest.distance_km < descendiest.distance_km

    def test_equal_distance_splits_are_not_produced(self, alpine_route):
        """If every segment were the same length, the effort model did nothing."""
        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START)
        lengths = [s.distance_km for s in plan.segments]
        assert max(lengths) - min(lengths) > 1.0

    def test_fatigue_makes_early_segments_longer_on_uniform_terrain(self):
        """On a flat course the only thing left to vary segments is fatigue."""
        route = synthetic_route([1000.0] * 2000)
        plan = build_plan(
            route, target_hours=4, start_time=RACE_START,
            fatigue=FatigueCurve(0.5),
        )
        lengths = [s.distance_km for s in plan.segments]
        assert lengths == sorted(lengths, reverse=True)

    def test_without_fatigue_a_flat_course_splits_evenly(self):
        route = synthetic_route([1000.0] * 2000)
        plan = build_plan(
            route, target_hours=4, start_time=RACE_START,
            fatigue=FatigueCurve(0.0),
        )
        lengths = [s.distance_km for s in plan.segments]
        # Steps are assigned whole to a segment, so the spread cannot go below
        # one step length -- 1999 steps do not divide evenly into 4 hours.
        step_km = route.step[1] / 1000.0
        assert max(lengths) - min(lengths) <= step_km * 1.001

    def test_jones_ross_is_gradient_blind_for_equal_distance_and_climb(self):
        """Characterises a KNOWN, ACCEPTED limitation.

        Jones-Ross is additive in distance and vertical metres, so packing
        2,000 m of climb into 2 km costs exactly what spreading it over 20 km
        costs. That is wrong in reality. It is accepted here because only 3.7%
        of this course exceeds 40% gradient, so the error is worth a few
        minutes at most -- and correcting it would cost the auditability that
        is the whole reason for choosing this model. See the spec's
        Limitations section. Tobler's ghost line is what surfaces the
        disagreement instead.
        """
        # Both: 400 steps, 40 km, exactly 2000 m of climb. The steep one
        # packs that climb into a tenth of the distance.
        gentle = synthetic_route([1000.0 + i * 5.0 for i in range(401)])
        steep = synthetic_route(
            [1000.0 + i * 50.0 for i in range(41)] + [3000.0] * 360
        )
        assert gentle.total_ascent == pytest.approx(steep.total_ascent)
        assert gentle.total_distance == pytest.approx(steep.total_distance)
        model = JonesRoss(10.0, 900.0, 1800.0)
        flat_fatigue = FatigueCurve(0.0)
        kw = dict(
            target_hours=None, model=model, start_time=RACE_START,
            fatigue=flat_fatigue,
        )
        t_gentle = build_plan(gentle, **kw).total_seconds
        t_steep = build_plan(steep, **kw).total_seconds
        assert t_steep == pytest.approx(t_gentle, rel=1e-6)

    def test_cumulative_time_is_monotonic(self, alpine_route):
        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START)
        assert np.all(np.diff(plan.cumulative_seconds) >= 0)


class TestComparisonModel:
    def test_tobler_plan_is_computed_alongside(self, alpine_route):
        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START)
        assert plan.tobler_km_at_hour is not None
        assert len(plan.tobler_km_at_hour) == 22

    def test_both_models_finish_at_the_full_course_distance(self, alpine_route):
        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START)
        course_km = alpine_route.total_distance / 1000
        assert plan.tobler_km_at_hour[-1] == pytest.approx(course_km, abs=0.01)
        assert plan.segments[-1].end_km == pytest.approx(course_km, abs=0.01)


class TestToblerStability:
    """Tobler is exponential in gradient; raw 3 m steps make it explode."""

    def test_ghost_line_is_monotonic(self, alpine_route):
        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START)
        assert np.all(np.diff(plan.tobler_km_at_hour) > 0)

    def test_no_hour_covers_an_implausible_distance(self, alpine_route):
        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START)
        per_hour = np.diff(np.concatenate([[0.0], plan.tobler_km_at_hour]))
        assert per_hour.max() < 12.0, "nobody covers 12 km in an hour here"

    def test_raw_step_gradients_would_be_absurd(self, alpine_route):
        """Guards the actual bug: on raw steps Tobler returned 4,911 hours."""
        speed_ms = tobler_kmh(alpine_route.gradient[1:]) * 1000.0 / 3600.0
        raw_hours = np.sum(alpine_route.step[1:] / np.clip(speed_ms, 1e-6, None)) / 3600
        assert raw_hours > 1000

        profile = alpine_route.resample(100.0)
        speed_ms = tobler_kmh(profile.gradient[1:]) * 1000.0 / 3600.0
        resampled_hours = np.sum(
            profile.step[1:] / np.clip(speed_ms, 1e-6, None)
        ) / 3600
        assert 15 < resampled_hours < 45

    def test_result_is_not_sensitive_to_the_resample_interval(self, alpine_route):
        """If the answer moved with the interval, the interval would be a fudge."""
        from legwork_ultra.pacing import _tobler_km_at_hours

        marks = np.arange(1, 23) * 3600.0
        fatigue = FatigueCurve()
        at50 = _tobler_km_at_hours(alpine_route, marks, 22 * 3600.0, 50.0, fatigue)
        at100 = _tobler_km_at_hours(alpine_route, marks, 22 * 3600.0, 100.0, fatigue)
        assert np.max(np.abs(at50 - at100)) < 2.0


class TestToblerIsSlowedToo:
    """The comparison line gets the plan's own fatigue, or it measures the
    setting instead of the terrain."""

    @staticmethod
    def _marks(plan):
        return np.array([s.end_seconds for s in plan.segments])

    def test_the_ghost_line_is_the_helper_run_with_the_plans_own_curve(
        self, alpine_route
    ):
        from legwork_ultra.pacing import _tobler_km_at_hours

        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START,
                          fatigue=FatigueCurve(0.5))
        again = _tobler_km_at_hours(alpine_route, self._marks(plan),
                                    plan.total_seconds, fatigue=plan.fatigue)
        assert np.allclose(plan.tobler_km_at_hour, again, atol=1e-9)

    def test_slowing_it_moves_the_line_by_more_than_the_gap_it_closes(
        self, alpine_route
    ):
        """At 50% the unslowed line sat 5.42 km from the plan at hour 10 and
        the slowed one is never further than 1.89 km, so the two Tobler lines
        differ by at least 5.42 - 1.89 = 3.5 km there. Under 3 km would mean
        the curve had not been applied."""
        from legwork_ultra.pacing import _tobler_km_at_hours

        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START,
                          fatigue=FatigueCurve(0.5))
        unslowed = _tobler_km_at_hours(alpine_route, self._marks(plan),
                                       plan.total_seconds)
        assert np.max(np.abs(plan.tobler_km_at_hour - unslowed)) > 3.0

    def test_a_curve_of_zero_leaves_the_line_where_it_was(self, alpine_route):
        from legwork_ultra.pacing import _tobler_km_at_hours

        marks = np.arange(1, 23) * 3600.0
        none = _tobler_km_at_hours(alpine_route, marks, 22 * 3600.0)
        zero = _tobler_km_at_hours(alpine_route, marks, 22 * 3600.0,
                                   fatigue=FatigueCurve(0.0))
        assert np.allclose(none, zero, atol=1e-9)

    @pytest.mark.parametrize("slowdown", [0.27, 0.5, 1.0])
    def test_the_gap_between_the_models_is_no_larger_than_with_fatigue_off(
        self, alpine_route, slowdown
    ):
        """Unslowed, the gap grew with the setting (8.5 km at 100%) because it
        was measuring the setting. Matched, it never exceeds the 2.18 km that
        fatigue-off leaves, which is the two models disagreeing about terrain,
        and that is what the line is for."""

        def widest(x, slowed=True):
            from legwork_ultra.pacing import _tobler_km_at_hours
            plan = build_plan(alpine_route, target_hours=22,
                              start_time=RACE_START, fatigue=FatigueCurve(x))
            jr = np.array([s.end_km for s in plan.segments])
            tobler = (
                plan.tobler_km_at_hour if slowed
                else _tobler_km_at_hours(
                    alpine_route, self._marks(plan), plan.total_seconds
                )
            )
            return np.max(np.abs(jr - tobler))

        assert widest(slowdown) < widest(slowdown, slowed=False)
        assert widest(slowdown) <= widest(0.0) + 0.1

    @pytest.mark.parametrize("slowdown", [0.0, 0.27, 1.0])
    def test_no_setting_makes_an_hour_implausible_on_either_line(
        self, alpine_route, slowdown
    ):
        plan = build_plan(alpine_route, target_hours=22, start_time=RACE_START,
                          fatigue=FatigueCurve(slowdown))
        for line in (np.array([s.end_km for s in plan.segments]),
                     plan.tobler_km_at_hour):
            per_hour = np.diff(np.concatenate([[0.0], line]))
            assert per_hour.max() < 12.0

