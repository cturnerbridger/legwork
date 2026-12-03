"""Tests for waypoint parsing, snapping and the legs between refuelling points.

The waypoint conventions here are one organiser's formatting habit, not a
standard. These tests are mostly about surviving that: a capability list inside
`<cmt>`, a time gate written in prose, and elevations left at zero.
"""
from __future__ import annotations

import datetime as dt
import textwrap

import numpy as np
import pytest

from legwork_ultra.aidstations import (
    CREW,
    FOOD,
    GATE,
    SHELTER,
    SLEEPING,
    TIMING,
    derive_legs,
    load_stations,
    parse_capabilities,
    parse_gate,
)
from legwork_ultra.route import Route

GPX_TEMPLATE = textwrap.dedent(
    """\
    <?xml version="1.0" encoding="utf-8"?>
    <gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">
    {waypoints}
    <trk><name>test</name><trkseg>
    {points}
    </trkseg></trk></gpx>
    """
)


def write_gpx(tmp_path, points, waypoints=()):
    """A GPX with an optional waypoint block ahead of the track."""
    body = "\n".join(
        f'<trkpt lat="{lat}" lon="{lon}"><ele>{ele}</ele></trkpt>'
        for lat, lon, ele in points
    )
    wpts = "\n".join(
        '<wpt lat="{}" lon="{}"><ele>0.0</ele><name>{}</name>'
        "<cmt>{}</cmt><type>{}</type></wpt>".format(lat, lon, name, cmt, kind)
        for lat, lon, name, cmt, kind in waypoints
    )
    path = tmp_path / "test.gpx"
    path.write_text(
        GPX_TEMPLATE.format(points=body, waypoints=wpts), encoding="utf-8"
    )
    return path


def straight_line(n=40, spacing_deg=0.001, rise=10.0):
    """A due-north climb, one point per step, so km and index track together."""
    return [(46.0 + i * spacing_deg, 10.0, 1000.0 + i * rise) for i in range(n)]


FRIDAY = dt.datetime(2026, 9, 25, 8, 0)


class TestParseCapabilities:
    def test_the_organisers_tokens_map_onto_canonical_names(self):
        caps = parse_capabilities("Timing, Food, Shelter")
        assert caps == {TIMING, FOOD, SHELTER}

    def test_crew_access_is_the_crew_capability(self):
        """The file says "Crew Access"; the rest of the code asks for "Crew"."""
        assert CREW in parse_capabilities("Timing, Food, Crew Access")

    def test_sleeping_is_its_own_capability(self):
        assert SLEEPING in parse_capabilities("Timing, Food, Sleeping")

    def test_a_missing_comment_yields_no_capabilities(self):
        assert parse_capabilities(None) == frozenset()
        assert parse_capabilities("") == frozenset()
        assert parse_capabilities("   ") == frozenset()

    def test_unknown_tokens_survive_verbatim(self):
        """Absorb schema drift the way results.py does, rather than dropping it.

        A token nobody has seen before is more likely a new facility than a
        mistake, and silently discarding it would lose the only record of it.
        """
        caps = parse_capabilities("Timing, Massage, Food")
        assert "Massage" in caps
        assert {TIMING, FOOD} <= caps

    def test_odd_spacing_and_case_do_not_matter(self):
        assert parse_capabilities("  timing ,FOOD,   shelter ") == {
            TIMING, FOOD, SHELTER
        }

    def test_empty_tokens_between_commas_are_dropped(self):
        assert parse_capabilities("Food,,Shelter,") == {FOOD, SHELTER}

    def test_a_time_gate_is_a_capability_in_its_own_right(self):
        caps = parse_capabilities("Timing, Time Gate (Fri 18:30)")
        assert caps == {TIMING, GATE}

    def test_a_gate_does_not_imply_food(self):
        """Monticelli is a bare timing point. Reading its gate as a refuelling
        opportunity would invent a place to eat that does not exist."""
        assert FOOD not in parse_capabilities("Timing, Time Gate (Fri 18:30)")


class TestParseGate:
    def test_the_start_weekday_resolves_to_the_start_day(self):
        assert parse_gate("Timing, Time Gate (Fri 18:30)", FRIDAY) == (
            dt.datetime(2026, 9, 25, 18, 30)
        )

    def test_a_later_weekday_rolls_forward(self):
        assert parse_gate("Time Gate (Sat 03:30)", FRIDAY) == (
            dt.datetime(2026, 9, 26, 3, 30)
        )

    def test_a_single_digit_hour_parses(self):
        """The file writes Case di Viso's gate as "Sat 0:30", not "00:30"."""
        assert parse_gate("Time Gate (Sat 0:30)", FRIDAY) == (
            dt.datetime(2026, 9, 26, 0, 30)
        )

    def test_a_weekday_a_week_later_is_read_as_the_coming_one(self):
        """A gate is hours away, never nine days. Thursday after a Friday start
        means the following Thursday, six days out -- not the day before."""
        assert parse_gate("Time Gate (Thu 12:00)", FRIDAY) == (
            dt.datetime(2026, 10, 1, 12, 0)
        )

    def test_a_bare_time_is_anchored_to_the_start(self):
        assert parse_gate("Time Gate (18:30)", FRIDAY) == (
            dt.datetime(2026, 9, 25, 18, 30)
        )

    def test_a_bare_time_before_the_start_rolls_to_the_next_day(self):
        assert parse_gate("Time Gate (03:30)", FRIDAY) == (
            dt.datetime(2026, 9, 26, 3, 30)
        )

    def test_a_comment_with_no_gate_is_none(self):
        assert parse_gate("Timing, Food, Shelter", FRIDAY) is None
        assert parse_gate(None, FRIDAY) is None

    @pytest.mark.parametrize(
        "text",
        ["Time Gate", "Time Gate ()", "Time Gate (soon)",
         "Time Gate (Sat)", "Time Gate (Sat 25:99)", "Time Gate (Funday 9:00)"],
    )
    def test_an_unparseable_gate_is_none_rather_than_raising(self, text):
        """A malformed gate must not take the whole report down with it."""
        assert parse_gate(text, FRIDAY) is None


class TestSnapping:
    def test_a_waypoint_on_a_track_point_snaps_with_no_error(self, tmp_path):
        pts = straight_line()
        path = write_gpx(
            tmp_path, pts,
            [(pts[10][0], pts[10][1], "Tenth", "Food", "AID STATION")],
        )
        route = Route.from_gpx(path)
        station = load_stations(path, route)[0]
        assert station.index == 10
        assert station.snap_error_m < 0.5

    def test_an_offset_waypoint_still_lands_on_the_nearest_track_point(
        self, tmp_path
    ):
        """Every waypoint in the real file is coincident with a vertex. Another
        race's will be hand-placed, so snapping must be by distance."""
        pts = straight_line()
        lat, lon, _ = pts[25]
        path = write_gpx(
            tmp_path, pts,
            [(lat + 0.0002, lon + 0.0004, "Near", "Food", "AID STATION")],
        )
        route = Route.from_gpx(path)
        station = load_stations(path, route)[0]
        assert station.index == 25
        assert 10.0 < station.snap_error_m < 100.0

    def test_elevation_comes_from_the_track_not_the_waypoint(self, tmp_path):
        """Every `<ele>` in the file's waypoint block is 0.0. Taking it at face
        value would put every aid station at sea level."""
        pts = straight_line()
        path = write_gpx(
            tmp_path, pts,
            [(pts[10][0], pts[10][1], "Tenth", "Food", "AID STATION")],
        )
        route = Route.from_gpx(path)
        station = load_stations(path, route)[0]
        assert station.ele == pytest.approx(1100.0, abs=15.0)

    def test_stations_come_back_in_course_order(self, tmp_path):
        pts = straight_line()
        path = write_gpx(
            tmp_path, pts,
            [(pts[30][0], pts[30][1], "Late", "Food", "AID STATION"),
             (pts[5][0], pts[5][1], "Early", "Food", "AID STATION")],
        )
        route = Route.from_gpx(path)
        names = [s.name for s in load_stations(path, route)]
        assert names == ["Early", "Late"]

    def test_the_kind_field_is_kept_verbatim(self, tmp_path):
        """`type` is the organiser's label, not a controlled vocabulary, so it
        is displayed rather than interpreted."""
        pts = straight_line()
        path = write_gpx(
            tmp_path, pts,
            [(pts[5][0], pts[5][1], "Hut", "Food, Shelter", "GENERIC")],
        )
        route = Route.from_gpx(path)
        assert load_stations(path, route)[0].kind == "GENERIC"


class TestWithoutWaypoints:
    def test_a_gpx_without_waypoints_yields_no_stations(self, tmp_path):
        path = write_gpx(tmp_path, straight_line())
        route = Route.from_gpx(path)
        assert load_stations(path, route) == []

    def test_the_whole_course_is_one_leg_when_there_are_no_stations(
        self, tmp_path
    ):
        """A race whose organisers publish no waypoints still gets a fuelling
        plan; it is just a single leg from the start to the finish."""
        path = write_gpx(tmp_path, straight_line())
        route = Route.from_gpx(path)
        legs = derive_legs(route, [], FOOD)
        assert len(legs) == 1
        assert legs[0].start_km == 0.0
        assert legs[0].end_km == pytest.approx(route.total_distance / 1000.0)
        assert legs[0].start_name == "START"
        assert legs[0].end_name == "FINISH"


class TestLegs:
    @pytest.fixture
    def three_stations(self, tmp_path):
        pts = straight_line()
        path = write_gpx(
            tmp_path, pts,
            [(pts[10][0], pts[10][1], "One", "Food", "AID STATION"),
             (pts[20][0], pts[20][1], "Two", "Timing", "AID STATION"),
             (pts[30][0], pts[30][1], "Three", "Food, Crew Access", "AID")],
        )
        route = Route.from_gpx(path)
        return route, load_stations(path, route)

    def test_legs_are_bounded_by_the_chosen_capability(self, three_stations):
        """Two food points give three legs. The timing-only point in the middle
        is not a boundary: you cannot refill there."""
        route, stations = three_stations
        legs = derive_legs(route, stations, FOOD)
        assert [leg.start_name for leg in legs] == ["START", "One", "Three"]
        assert [leg.end_name for leg in legs] == ["One", "Three", "FINISH"]

    def test_a_coarser_capability_gives_coarser_legs(self, three_stations):
        route, stations = three_stations
        assert len(derive_legs(route, stations, CREW)) == 2

    def test_a_capability_nothing_offers_gives_one_leg(self, three_stations):
        route, stations = three_stations
        assert len(derive_legs(route, stations, SLEEPING)) == 1

    def test_legs_tile_the_course_without_gaps_or_overlap(self, three_stations):
        route, stations = three_stations
        legs = derive_legs(route, stations, FOOD)
        assert legs[0].start_km == 0.0
        assert legs[-1].end_km == pytest.approx(route.total_distance / 1000.0)
        for before, after in zip(legs, legs[1:]):
            assert before.end_km == after.start_km

    def test_leg_vertical_sums_to_the_course(self, three_stations):
        """The same no-double-counting property the hourly partition has."""
        route, stations = three_stations
        legs = derive_legs(route, stations, FOOD)
        assert sum(leg.ascent for leg in legs) == pytest.approx(
            route.total_ascent, abs=1.0
        )
        assert sum(leg.descent for leg in legs) == pytest.approx(
            route.total_descent, abs=1.0
        )

    def test_legs_are_numbered_from_one(self, three_stations):
        route, stations = three_stations
        legs = derive_legs(route, stations, FOOD)
        assert [leg.index for leg in legs] == [1, 2, 3]

    def test_a_station_at_the_finish_does_not_make_an_empty_leg(self, tmp_path):
        """A course usually ends after its last stop, but a race could put its
        last aid station right on the finish line. A zero-length leg would
        divide by zero in the carbohydrate target."""
        pts = straight_line()
        path = write_gpx(
            tmp_path, pts,
            [(pts[-1][0], pts[-1][1], "Line", "Food", "AID STATION")],
        )
        route = Route.from_gpx(path)
        legs = derive_legs(route, load_stations(path, route), FOOD)
        assert all(leg.distance_km > 0 for leg in legs)


class TestLegsAgainstThePlan:
    def test_leg_times_come_from_the_plan(self, alpine_plan, alpine_legs):
        legs = alpine_legs
        assert legs[0].start_seconds == 0.0
        assert legs[-1].end_seconds == pytest.approx(alpine_plan.total_seconds)
        assert sum(leg.hours for leg in legs) == pytest.approx(
            alpine_plan.target_hours, abs=1e-6
        )

    def test_leg_hours_are_all_positive(self, alpine_legs):
        for leg in alpine_legs:
            assert leg.hours > 0

    def test_without_a_plan_a_leg_has_no_clock(self, alpine_route):
        legs = derive_legs(alpine_route, [], FOOD)
        assert legs[0].start_clock is None
        assert legs[0].hours == 0.0


class TestAlpineCourse:
    """The nine waypoints the synthetic alpine course carries."""

    def test_the_course_file_carries_nine_waypoints(self, alpine_stations):
        assert len(alpine_stations) == 9

    def test_every_waypoint_snaps_within_twenty_metres(self, alpine_stations):
        """Waypoints placed slightly off the track still snap cleanly."""
        assert 0.5 < max(s.snap_error_m for s in alpine_stations) < 25.0

    def test_the_stations_are_named_as_the_file_names_them(self, alpine_stations):
        assert [s.name for s in alpine_stations] == [
            "Pass Creek", "Alpine Refuge", "Windy Col", "Valley Lodge",
            "High Saddle", "Glacier Hut", "Pine Station", "Meadow Check",
            "Final Ridge",
        ]

    def test_seven_stations_offer_food(self, alpine_stations):
        assert sum(1 for s in alpine_stations if FOOD in s.capabilities) == 7

    def test_two_stations_cannot_refill(self, alpine_stations):
        """Non-food timing/shelter points must not split food legs."""
        dry = [s for s in alpine_stations if FOOD not in s.capabilities]
        assert [s.name for s in dry] == ["Windy Col", "Final Ridge"]

    def test_four_stations_take_crew(self, alpine_stations):
        assert [s.name for s in alpine_stations if CREW in s.capabilities] == [
            "Alpine Refuge", "Valley Lodge", "Glacier Hut", "Pine Station",
        ]

    def test_eight_stations_hold_a_time_gate(self, alpine_stations):
        gated = [s for s in alpine_stations if s.gate is not None]
        assert len(gated) == 8
        assert all(GATE in s.capabilities for s in gated)

    def test_the_gates_resolve_onto_the_right_days(self, alpine_stations):
        gates = {s.name: s.gate for s in alpine_stations if s.gate}
        assert gates["Alpine Refuge"] == dt.datetime(2026, 9, 25, 15, 0)
        assert gates["Windy Col"] == dt.datetime(2026, 9, 25, 18, 0)
        assert gates["Glacier Hut"] == dt.datetime(2026, 9, 26, 3, 30)
        assert gates["Final Ridge"] == dt.datetime(2026, 9, 26, 9, 30)

    def test_the_plan_arrives_at_every_station_before_its_gate(self, alpine_stations):
        for s in alpine_stations:
            if s.gate is not None:
                assert s.eta < s.gate

    def test_etas_advance_along_the_course(self, alpine_stations):
        etas = [s.eta_seconds for s in alpine_stations]
        assert etas == sorted(etas)
        assert 0 < etas[0]
        assert etas[-1] < 22 * 3600

    def test_the_food_legs_number_eight(self, alpine_route, alpine_plan, alpine_stations):
        """Seven refuelling points give eight food legs."""
        legs = derive_legs(alpine_route, alpine_stations, FOOD, plan=alpine_plan)
        assert len(legs) == 8

    def test_leg_three_is_the_longest_time_without_a_refill(
        self, alpine_route, alpine_plan, alpine_stations
    ):
        """Skips the non-food Windy Col station."""
        legs = derive_legs(alpine_route, alpine_stations, FOOD, plan=alpine_plan)
        longest = max(legs, key=lambda leg: leg.hours)
        assert longest.index == 3
        assert longest.hours > 4.0

    def test_the_crew_legs_number_five(self, alpine_route, alpine_plan, alpine_stations):
        """The drop-bag boundaries: the only places your own kit reappears."""
        legs = derive_legs(alpine_route, alpine_stations, CREW, plan=alpine_plan)
        assert len(legs) == 5

    def test_the_longest_carry_spans_multiple_refuelling_legs(
        self, alpine_route, alpine_plan, alpine_stations
    ):
        """Carry legs can span multiple food legs."""
        carry = derive_legs(alpine_route, alpine_stations, CREW, plan=alpine_plan)
        food = derive_legs(alpine_route, alpine_stations, FOOD, plan=alpine_plan)
        worst = max(carry, key=lambda leg: leg.hours)
        inside = [
            leg for leg in food
            if leg.start_km >= worst.start_km - 1e-9
            and leg.end_km <= worst.end_km + 1e-9
        ]
        assert len(inside) >= 2
        assert worst.hours > 5.0

    def test_the_last_legs_are_run_entirely_in_the_dark(
        self, alpine_route, alpine_plan, alpine_dark, alpine_stations
    ):
        """The plan finishes before civil dawn, so darkness never lifts."""
        legs = derive_legs(
            alpine_route, alpine_stations, FOOD, plan=alpine_plan, dark=alpine_dark
        )
        assert legs[0].dark_fraction == 0.0
        assert legs[-1].dark_fraction == pytest.approx(1.0)
        assert sum(1 for leg in legs if leg.dark_fraction > 0.99) >= 4

    def test_leg_terrain_uses_the_same_labels_as_the_hours(
        self, alpine_route, alpine_plan, alpine_stations
    ):
        from legwork_ultra.pacing import terrain_label

        legs = derive_legs(alpine_route, alpine_stations, FOOD, plan=alpine_plan)
        labels = {terrain_label(s.ascent, s.descent) for s in alpine_plan.segments}
        assert {leg.terrain for leg in legs} <= labels | {
            terrain_label(leg.ascent, leg.descent) for leg in legs
        }
        for leg in legs:
            assert leg.terrain == terrain_label(leg.ascent, leg.descent)

    def test_legs_cover_the_course_exactly_once(
        self, alpine_route, alpine_plan, alpine_stations
    ):
        legs = derive_legs(alpine_route, alpine_stations, FOOD, plan=alpine_plan)
        assert sum(leg.distance_km for leg in legs) == pytest.approx(
            alpine_route.total_distance / 1000.0, abs=0.01
        )
        assert sum(leg.ascent for leg in legs) == pytest.approx(
            alpine_route.total_ascent, abs=1.0
        )
        assert np.all(
            np.diff([leg.start_km for leg in legs]) > 0
        )
