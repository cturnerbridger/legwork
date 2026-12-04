"""Figures: colour encoding, geometry and the data actually plotted.

These tests cover the things a screenshot cannot check cheaply -- that the
diverging midpoint is grey, that no series is painted by rank, that the marks
carry the numbers they claim to. Layout still gets looked at by eye.
"""
from __future__ import annotations

import base64
import dataclasses
from dataclasses import replace
import datetime as dt
import json

import numpy as np
import pytest

from legwork_ultra import charts, theme
from legwork_ultra.conditions import course_weather
from legwork_ultra.theme import DARK, LIGHT, categorical
from legwork_ultra.thermal import STANDARD_LAPSE_C_PER_KM


def _rgb(hexstr: str) -> tuple[int, int, int]:
    return tuple(int(hexstr[i:i + 2], 16) for i in (1, 3, 5))


def _decoded(values) -> np.ndarray:
    """A serialised array as floats, whichever way plotly wrote it.

    Up to plotly 5 it is a list with null for a missing value; from plotly 6
    it is a packed typed array, `{"dtype": "f8", "bdata": <base64>}`, where a
    missing value stays NaN. plotly.js reads both, and draws either as a gap.
    """
    if isinstance(values, dict):
        raw = base64.b64decode(values["bdata"])
        return np.frombuffer(raw, dtype=values["dtype"]).astype(float)
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def _refuse(constant: str):
    raise ValueError("bare {} in the figure's JSON".format(constant))


def _is_grey(hexstr: str, tolerance: int = 6) -> bool:
    r, g, b = _rgb(hexstr)
    return max(r, g, b) - min(r, g, b) <= tolerance


class TestColourHelpers:
    def test_lerp_endpoints_are_the_inputs(self):
        assert charts._lerp("#000000", "#ffffff", 0.0) == "#000000"
        assert charts._lerp("#000000", "#ffffff", 1.0) == "#ffffff"

    def test_lerp_midpoint_is_halfway_in_each_channel(self):
        assert charts._lerp("#000000", "#ffffff", 0.5) == "#808080"

    def test_is_dark_distinguishes_the_two_palettes(self):
        assert charts._is_dark(DARK)
        assert not charts._is_dark(LIGHT)

    @pytest.mark.parametrize("palette", [LIGHT, DARK])
    def test_midpoint_is_grey(self, palette):
        assert _is_grey(charts._midpoint(palette))

    @pytest.mark.parametrize("palette", [LIGHT, DARK])
    def test_midpoint_is_visible_against_the_surface(self, palette):
        """The whole point of nudging it off `neutral`."""
        mid = sum(_rgb(charts._midpoint(palette)))
        surface = sum(_rgb(palette.surface))
        assert abs(mid - surface) > 30

    @pytest.mark.parametrize("palette", [LIGHT, DARK])
    def test_zero_gets_the_grey_midpoint_not_a_pole(self, palette):
        """The bug this test exists for: a flat band painted in the descent hue."""
        colours = charts._diverging(palette, np.array([-2.0, 0.0, 2.0]), floor=0.0)
        assert colours[1] == charts._midpoint(palette)
        assert _is_grey(colours[1])

    def test_poles_take_their_sign_from_the_value(self):
        colours = charts._diverging(LIGHT, np.array([-1.0, 1.0]))
        assert colours[0] == LIGHT.descent
        assert colours[1] == LIGHT.climb

    def test_magnitude_is_normalised_against_the_largest_present(self):
        """Half the peak lands between the midpoint and the pole."""
        colours = charts._diverging(LIGHT, np.array([5.0, 10.0]), floor=0.0)
        assert colours[1] == LIGHT.climb
        assert colours[0] != LIGHT.climb
        assert colours[0] != charts._midpoint(LIGHT)

    def test_floor_lifts_the_smallest_value_clear_of_the_midpoint(self):
        near = charts._diverging(LIGHT, np.array([0.01, 10.0]), floor=0.25)[0]
        flat = charts._diverging(LIGHT, np.array([0.01, 10.0]), floor=0.0)[0]
        assert near != flat
        assert near != charts._midpoint(LIGHT)

    def test_all_zero_input_does_not_divide_by_zero(self):
        assert charts._diverging(LIGHT, np.array([0.0, 0.0])) == [
            charts._midpoint(LIGHT)
        ] * 2


class TestCategoricalSlots:
    """The five identity hues, and the refusal to invent a sixth."""

    @pytest.mark.parametrize("palette", [LIGHT, DARK])
    def test_five_slots_come_back_in_a_fixed_order(self, palette):
        slots = categorical(palette)
        assert slots[0] == palette.series_1
        assert slots[-1] == palette.series_5
        assert categorical(palette, 3) == slots[:3]

    @pytest.mark.parametrize("palette", [LIGHT, DARK])
    def test_the_five_hues_are_all_different(self, palette):
        assert len(set(categorical(palette))) == 5

    @pytest.mark.parametrize("palette", [LIGHT, DARK])
    def test_none_of_them_is_grey(self, palette):
        """A categorical slot has to carry hue; grey is the diverging middle."""
        assert not any(_is_grey(c) for c in categorical(palette))

    def test_asking_for_a_sixth_series_raises_rather_than_cycling(self):
        """The lesson: a repeated hue says two entities are one entity.

        Wrapping around is the tempting implementation and the wrong one, so
        the palette refuses and makes the caller choose a grouping.
        """
        with pytest.raises(ValueError, match="cycling is not an option"):
            categorical(LIGHT, 6)


class TestKmAt:
    def test_start_is_zero(self, alpine_plan):
        assert charts.km_at(alpine_plan, alpine_plan.start_time) == pytest.approx(0.0)

    def test_finish_is_the_course_length(self, alpine_plan):
        km = charts.km_at(alpine_plan, alpine_plan.finish_time)
        assert km == pytest.approx(alpine_plan.route.dist[-1] / 1000.0, abs=0.01)

    def test_before_the_start_clamps_rather_than_extrapolating(self, alpine_plan):
        before = alpine_plan.start_time - dt.timedelta(hours=3)
        assert charts.km_at(alpine_plan, before) == pytest.approx(0.0)

    def test_after_the_finish_clamps(self, alpine_plan):
        after = alpine_plan.finish_time + dt.timedelta(hours=3)
        assert charts.km_at(alpine_plan, after) == pytest.approx(
            alpine_plan.route.dist[-1] / 1000.0, abs=0.01
        )

    def test_hour_boundaries_match_the_segments(self, alpine_plan):
        """Within one track step: the cut lands on a point, km_at interpolates.

        The track's longest step is 307 m, so that is the honest tolerance --
        a tighter one would be asserting something the partition never claimed.
        """
        longest_step_km = float(np.diff(alpine_plan.route.dist).max()) / 1000.0
        for seg in alpine_plan.segments:
            drift = abs(charts.km_at(alpine_plan, seg.end_clock) - seg.end_km)
            assert drift <= longest_step_km, "hour {}".format(seg.index)


@pytest.fixture(scope="module", params=[LIGHT, DARK], ids=["light", "dark"])
def palette(request):
    return request.param


class TestElevationProfile:
    def test_plots_the_whole_course(self, alpine_plan, palette):
        fig = charts.elevation_profile(alpine_plan, palette)
        x = fig.data[0].x
        assert x[0] == pytest.approx(0.0, abs=0.05)
        assert x[-1] == pytest.approx(alpine_plan.route.dist[-1] / 1000.0, abs=0.1)

    def test_one_band_and_one_hairline_per_hour(self, alpine_plan, palette):
        fig = charts.elevation_profile(alpine_plan, palette)
        lines = [s for s in fig.layout.shapes if s.type == "line"]
        assert len(lines) == len(alpine_plan.segments)

    def test_hour_numbers_are_annotated(self, alpine_plan, palette):
        fig = charts.elevation_profile(alpine_plan, palette)
        texts = [a.text for a in fig.layout.annotations]
        for seg in alpine_plan.segments:
            assert str(seg.index) in texts

    def test_darkness_adds_a_strip_and_a_note(self, alpine_plan, alpine_dark, palette):
        plain = charts.elevation_profile(alpine_plan, palette)
        lit = charts.elevation_profile(alpine_plan, palette, dark=alpine_dark)
        assert len(lit.layout.shapes) == len(plain.layout.shapes) + len(alpine_dark)
        assert any("dark" in a.text for a in lit.layout.annotations)

    def test_climbs_are_labelled_with_their_gain(self, alpine_plan, alpine_climbs, palette):
        fig = charts.elevation_profile(alpine_plan, palette, climbs=alpine_climbs)
        biggest = max(alpine_climbs, key=lambda c: c.gain if c.is_climb else 0)
        labels = [a.text for a in fig.layout.annotations]
        assert any("{:,.0f}".format(biggest.gain) in t for t in labels)

    def test_stations_are_marked_where_the_track_is_not_where_they_say(
        self, alpine_plan, alpine_stations, palette
    ):
        """The lesson: every waypoint in the course file has `<ele>0.0</ele>`.

        Plotting the waypoint's own elevation would draw nine mountain aid
        stations along the bottom axis, so the marker takes the height of the
        track point it snapped to.
        """
        fig = charts.elevation_profile(alpine_plan, palette, stations=alpine_stations)
        marks = fig.data[-1]
        assert marks.mode == "markers"
        assert len(marks.y) == len(alpine_stations)
        assert min(marks.y) > 1000.0
        for got, station in zip(marks.y, alpine_stations):
            assert float(got) == pytest.approx(station.ele, abs=0.05)

    def test_a_station_marker_names_itself_on_hover(
        self, alpine_plan, alpine_stations, palette
    ):
        fig = charts.elevation_profile(alpine_plan, palette, stations=alpine_stations)
        names = [row[0] for row in fig.data[-1].customdata]
        assert names == [s.name for s in alpine_stations]

    def test_the_legend_appears_only_once_there_is_a_second_series(
        self, alpine_plan, alpine_stations, palette
    ):
        plain = charts.elevation_profile(alpine_plan, palette)
        marked = charts.elevation_profile(alpine_plan, palette, stations=alpine_stations)
        assert not plain.layout.showlegend
        assert marked.layout.showlegend
        assert len(marked.data) == len(plain.data) + 1

    def test_a_course_with_no_waypoints_still_draws(self, alpine_plan, palette):
        """A race need not publish any, and the figure predates them."""
        fig = charts.elevation_profile(alpine_plan, palette, stations=[])
        assert len(fig.data) == 1
        assert not fig.layout.showlegend

    def test_headroom_clears_the_summit(self, alpine_plan, palette):
        fig = charts.elevation_profile(alpine_plan, palette)
        top = fig.layout.yaxis.range[1]
        assert top > float(alpine_plan.route.ele.max()) + 300

    def test_the_freezing_level_is_a_dashed_line_in_metres(
        self, alpine_plan, alpine_weather, palette
    ):
        fig = charts.elevation_profile(alpine_plan, palette, weather=alpine_weather)
        line = next(t for t in fig.data if t.name == "0 °C level (forecast)")
        assert line.line.dash == "dash"
        assert fig.layout.showlegend

    def test_the_stations_stay_on_top_of_the_freezing_level(
        self, alpine_plan, alpine_stations, alpine_weather, palette
    ):
        """Station tests read `fig.data[-1]`, so the new line goes beneath."""
        fig = charts.elevation_profile(alpine_plan, palette, stations=alpine_stations,
                                       weather=alpine_weather)
        assert fig.data[-1].name == "Aid stations"

    def test_the_axis_reaches_the_freezing_level(
        self, alpine_plan, alpine_weather, palette
    ):
        fig = charts.elevation_profile(alpine_plan, palette, weather=alpine_weather)
        assert fig.layout.yaxis.range[1] > float(np.nanmax(alpine_weather.freezing_m))

    def test_without_weather_nothing_changes(self, alpine_plan, palette):
        fig = charts.elevation_profile(alpine_plan, palette, weather=None)
        assert len(fig.data) == 1
        assert not fig.layout.showlegend


class TestFeelsLike:
    def test_three_series_in_categorical_order(
        self, alpine_plan, alpine_weather, palette
    ):
        fig = charts.feels_like(alpine_plan, alpine_weather, palette)
        assert [t.name for t in fig.data] == [
            "Feels like", "Air where you are", "Forecast at 1,900 m"]
        assert [t.line.color for t in fig.data] == list(categorical(palette, 3))

    def test_the_forecast_line_is_dotted_so_identity_is_not_colour_alone(
        self, alpine_plan, alpine_weather, palette
    ):
        fig = charts.feels_like(alpine_plan, alpine_weather, palette)
        assert [t.line.dash for t in fig.data] == [None, None, "dot"]

    def test_an_unadjusted_forecast_draws_no_forecast_line(
        self, alpine_plan, alpine_forecast, palette
    ):
        """It would lie exactly under the air line."""
        bare = dataclasses.replace(alpine_forecast, ele_m=None)
        w = course_weather(alpine_plan, bare, STANDARD_LAPSE_C_PER_KM)
        assert len(charts.feels_like(alpine_plan, w, palette).data) == 2

    def test_two_series_mean_a_legend(self, alpine_plan, alpine_weather, palette):
        fig = charts.feels_like(alpine_plan, alpine_weather, palette)
        assert fig.layout.showlegend
        assert fig.layout.hovermode == "x unified"

    def test_zero_is_marked_as_a_reference_line(
        self, alpine_plan, alpine_weather, palette
    ):
        fig = charts.feels_like(alpine_plan, alpine_weather, palette)
        zero = [s for s in fig.layout.shapes
                if s.type == "line" and s.yref == "y" and s.y0 == 0 and s.y1 == 0]
        assert len(zero) == 1

    def test_the_coldest_point_is_annotated(
        self, alpine_plan, alpine_weather, palette
    ):
        fig = charts.feels_like(alpine_plan, alpine_weather, palette)
        expected = "{:.1f}".format(alpine_weather.coldest.feels_c).replace("-", "\u2212")
        assert any(expected in (a.text or "") for a in fig.layout.annotations)

    def test_darkness_is_marked_as_on_the_profile(
        self, alpine_plan, alpine_weather, alpine_dark, palette
    ):
        plain = charts.feels_like(alpine_plan, alpine_weather, palette)
        lit = charts.feels_like(alpine_plan, alpine_weather, palette, dark=alpine_dark)
        assert len(lit.layout.shapes) == len(plain.layout.shapes) + len(alpine_dark)

    def test_where_the_forecast_does_not_reach_the_line_breaks(
        self, alpine_plan, alpine_forecast, palette
    ):
        """A missing hour reaches the page as a gap, never as a number.

        It used to assert a null in the y list, which held only up to plotly 5:
        from 6 the list is a packed array and the gap is a NaN inside it. So
        the array is decoded either way, and the JSON is parsed strictly,
        because a bare NaN token is not JSON at all.
        """
        late = dataclasses.replace(alpine_forecast, rows=tuple(
            r for r in alpine_forecast.rows
            if r.time >= dt.datetime(2026, 9, 25, 15)))
        w = course_weather(alpine_plan, late, STANDARD_LAPSE_C_PER_KM)
        text = charts.feels_like(alpine_plan, w, palette).to_json()
        y = json.loads(text, parse_constant=_refuse)["data"][0]["y"]
        assert np.isnan(_decoded(y)).any()


class TestRouteMap:
    def test_axes_are_locked_to_equal_scale(self, alpine_plan, palette):
        """A map with a stretched axis is a lie about the shape of the course."""
        fig = charts.route_map(alpine_plan, palette)
        assert fig.layout.yaxis.scaleanchor == "x"
        assert fig.layout.yaxis.scaleratio == 1

    def test_the_loop_closes(self, alpine_plan, palette):
        fig = charts.route_map(alpine_plan, palette)
        x, y = fig.data[0].x, fig.data[0].y
        assert abs(x[0] - x[-1]) < 0.2
        assert abs(y[0] - y[-1]) < 0.2

    def test_elevation_drives_the_colour_not_the_hour(self, alpine_plan, palette):
        """Twenty-two hours would need twenty-two categorical hues, which is
        over the ceiling of eight, so magnitude takes the sequential ramp."""
        fig = charts.route_map(alpine_plan, palette)
        trace = next(t for t in fig.data if t.name == "elevation")
        colours = np.asarray(trace.marker.color, dtype=float)
        assert colours.min() == pytest.approx(
            float(alpine_plan.route.ele.min()), abs=25
        )
        assert colours.max() == pytest.approx(
            float(alpine_plan.route.ele.max()), abs=25
        )

    def test_an_hour_marker_for_every_boundary(self, alpine_plan, palette):
        fig = charts.route_map(alpine_plan, palette)
        markers = [t for t in fig.data if t.mode and "markers" in t.mode]
        counts = [len(t.x) for t in markers]
        assert len(alpine_plan.segments) in counts or len(alpine_plan.segments) - 1 in counts


class TestGhostLine:
    def test_two_named_series(self, alpine_plan, palette):
        fig = charts.ghost_line(alpine_plan, palette)
        names = {t.name for t in fig.data if t.name}
        assert any("Jones" in n for n in names)
        assert any("Tobler" in n for n in names)

    def test_identity_is_not_colour_alone(self, alpine_plan, palette):
        """Two series means a legend, and the ghost is dashed as well."""
        fig = charts.ghost_line(alpine_plan, palette)
        assert fig.layout.showlegend
        dashes = {t.line.dash for t in fig.data if t.line is not None}
        assert "dot" in dashes or "dash" in dashes

    def test_both_lines_end_at_the_same_target(self, alpine_plan, palette):
        fig = charts.ghost_line(alpine_plan, palette)
        ends = [t.x[-1] for t in fig.data if t.x is not None and len(t.x) > 2]
        assert all(e == pytest.approx(alpine_plan.target_hours, abs=1.1) for e in ends)


class TestSegmentStrips:
    def test_one_panel_per_hour(self, alpine_plan, palette):
        fig = charts.segment_strips(alpine_plan, palette)
        assert len(fig.data) >= len(alpine_plan.segments)

    def test_every_panel_is_titled_with_its_hour(self, alpine_plan, palette):
        fig = charts.segment_strips(alpine_plan, palette)
        titles = " ".join(a.text for a in fig.layout.annotations)
        for seg in alpine_plan.segments:
            assert "{} - {}".format(seg.index, seg.start_clock.strftime("%H:%M")) in titles

    def test_climbing_hours_are_red_and_descending_hours_blue(self, alpine_plan, palette):
        fig = charts.segment_strips(alpine_plan, palette)
        for seg, trace in zip(alpine_plan.segments, fig.data):
            if abs(seg.net_ele) < 20:
                continue
            # Intensity carries the size of the change, so the mark is a
            # blend towards the pole rather than the pole itself. Hue is what
            # must be right.
            r, _, b = _rgb(trace.line.color)
            warmer = r > b
            assert warmer == (seg.net_ele > 0), "hour {}".format(seg.index)


class TestClimbInventory:
    def test_one_bar_per_feature(self, alpine_climbs, alpine_plan, palette):
        fig = charts.climb_inventory(alpine_climbs, alpine_plan, palette)
        assert len(fig.data[0].x) == len(alpine_climbs)

    def test_climbs_are_positive_and_descents_negative(
        self, alpine_climbs, alpine_plan, palette
    ):
        fig = charts.climb_inventory(alpine_climbs, alpine_plan, palette)
        ordered = sorted(alpine_climbs, key=lambda c: c.start_km)
        for climb, value in zip(ordered, fig.data[0].x):
            assert (value > 0) == climb.is_climb

    def test_the_axis_is_symmetric_in_scale_if_not_in_range(
        self, alpine_climbs, alpine_plan, palette
    ):
        """Room for the labels, but a metre is the same width on both sides."""
        fig = charts.climb_inventory(alpine_climbs, alpine_plan, palette)
        lo, hi = fig.layout.xaxis.range
        values = np.asarray(fig.data[0].x, dtype=float)
        assert lo < values.min()
        assert hi > values.max()
        assert fig.layout.xaxis.zeroline

    def test_features_are_ordered_along_the_course(
        self, alpine_climbs, alpine_plan, palette
    ):
        fig = charts.climb_inventory(alpine_climbs, alpine_plan, palette)
        labels = fig.layout.yaxis.ticktext
        starts = [float(label.split()[1].split("-")[0]) for label in labels]
        assert starts == sorted(starts)
        assert fig.layout.yaxis.autorange == "reversed"


class TestGradientDistribution:
    def test_shares_sum_to_the_whole_course(self, alpine_route, palette):
        fig = charts.gradient_distribution(alpine_route, palette)
        assert float(np.sum(fig.data[0].y)) == pytest.approx(100.0, abs=0.5)

    def test_the_flat_band_is_grey(self, alpine_route, palette):
        """Diverging encoding: hue means polarity, and flat has none."""
        fig = charts.gradient_distribution(alpine_route, palette)
        labels = list(fig.data[0].x)
        colours = list(fig.data[0].marker.color)
        flat = labels.index("-5 to +5%")
        assert _is_grey(colours[flat])

    def test_the_two_sides_take_different_hues(self, alpine_route, palette):
        fig = charts.gradient_distribution(alpine_route, palette)
        labels = list(fig.data[0].x)
        colours = list(fig.data[0].marker.color)
        steep_down = colours[labels.index("-40 to -25%")]
        steep_up = colours[labels.index("+25 to +40%")]
        assert _rgb(steep_down)[2] > _rgb(steep_down)[0]
        assert _rgb(steep_up)[0] > _rgb(steep_up)[2]

    def test_colour_follows_the_band_not_its_height(self, alpine_route, palette):
        """The flat band gets the grey midpoint regardless of bar height."""
        fig = charts.gradient_distribution(alpine_route, palette)
        labels = list(fig.data[0].x)
        colours = list(fig.data[0].marker.color)
        assert _is_grey(colours[labels.index("-5 to +5%")])
        assert not _is_grey(colours[int(np.asarray(fig.data[0].y, dtype=float).argmax())])

    def test_runs_on_a_resample_not_the_raw_track(self, alpine_route, palette):
        """Raw 3 m steps report gradients over 15,000%."""
        fig = charts.gradient_distribution(alpine_route, palette)
        shares = dict(zip(fig.data[0].x, fig.data[0].y))
        assert shares["below -40%"] + shares["above +40%"] < 5.0


class TestFieldPosition:
    def test_every_finisher_is_binned(self, alpine_fields, palette):
        field = next(iter(alpine_fields.values()))
        fig = charts.field_position(field, 22.0, palette)
        assert int(np.sum(fig.data[0].y)) == len(field)

    def test_the_target_is_marked_with_a_line(self, alpine_fields, palette):
        field = next(iter(alpine_fields.values()))
        fig = charts.field_position(field, 22.0, palette)
        lines = [s for s in fig.layout.shapes if s.type == "line"]
        assert any(s.x0 == pytest.approx(22.0) for s in lines)

    def test_bins_the_target_beats_are_emphasised(self, alpine_fields, palette):
        field = next(iter(alpine_fields.values()))
        fig = charts.field_position(field, 22.0, palette)
        colours = list(fig.data[0].marker.color)
        assert colours[0] == palette.series_1
        assert colours[-1] != palette.series_1

    def test_the_placing_is_stated_in_words(self, alpine_fields, palette):
        field = next(iter(alpine_fields.values()))
        fig = charts.field_position(field, 22.0, palette)
        text = " ".join(a.text for a in fig.layout.annotations)
        assert str(field.placing_for(22.0)) in text


class TestFuelStack:
    def test_each_leg_stacks_to_the_carbohydrate_it_carries(self, alpine_fuel,
                                                            palette):
        fig = charts.fuel_stack(alpine_fuel, palette)
        products = fig.data[:len(alpine_fuel.carb_products)]
        for i, leg in enumerate(alpine_fuel.legs):
            stacked = sum(float(t.y[i]) for t in products)
            expected = sum(
                p.carbs_g * n for p, n in zip(alpine_fuel.products, leg.counts)
                if p in alpine_fuel.carb_products
            )
            assert stacked == pytest.approx(expected, abs=0.05)

    def test_one_hue_per_product_taken_in_the_palettes_order(self, alpine_fuel,
                                                             palette):
        fig = charts.fuel_stack(alpine_fuel, palette)
        n = len(alpine_fuel.carb_products)
        hues = [t.marker.color for t in fig.data[:n]]
        assert hues == list(categorical(palette, n))
        assert len(set(hues)) == len(hues)

    def test_every_product_is_named_in_the_legend(self, alpine_fuel, palette):
        """Several series, so identity cannot rest on colour: the legend is not
        optional and the trace names have to be the product names."""
        fig = charts.fuel_stack(alpine_fuel, palette)
        assert fig.layout.showlegend
        names = [t.name for t in fig.data]
        for product in alpine_fuel.carb_products:
            assert product.name in names

    def test_the_zero_carb_product_gets_no_series(self, alpine_fuel, palette):
        """Not filtered out for tidiness: five slots is the whole categorical
        budget, and a sixth call to theme.categorical raises."""
        fig = charts.fuel_stack(alpine_fuel, palette)
        names = [t.name for t in fig.data]
        for product in alpine_fuel.products:
            if product.carbs_g <= 0:
                assert product.name not in names

    def test_segments_are_parted_by_a_surface_gap(self, alpine_fuel, palette):
        fig = charts.fuel_stack(alpine_fuel, palette)
        for trace in fig.data[:len(alpine_fuel.carb_products)]:
            assert trace.marker.line.color == palette.surface
            assert trace.marker.line.width == 2

    def test_the_target_is_marked_on_every_leg(self, alpine_fuel, palette):
        fig = charts.fuel_stack(alpine_fuel, palette)
        marks = fig.data[-1]
        assert marks.mode == "markers"
        assert len(marks.y) == len(alpine_fuel.legs)
        for got, leg in zip(marks.y, alpine_fuel.legs):
            assert float(got) == pytest.approx(leg.target_carbs, abs=0.05)

    def test_the_axis_names_the_station_each_leg_ends_at(self, alpine_fuel, palette):
        fig = charts.fuel_stack(alpine_fuel, palette)
        labels = list(fig.layout.xaxis.ticktext)
        assert len(labels) == len(alpine_fuel.legs)
        for leg in alpine_fuel.legs:
            assert any(leg.leg.end_name in t for t in labels)

    def test_the_target_trace_follows_the_charted_products(
        self, alpine_fuel, palette
    ):
        """The page indexes this figure's traces: trace s is the s-th charted
        product and the one after the last is the target. Pinned here so the
        page and the figure cannot drift apart."""
        fig = charts.fuel_stack(alpine_fuel, palette)
        n = len(alpine_fuel.carb_products)
        assert [t.name for t in fig.data[:n]] == [
            p.name for p in alpine_fuel.carb_products]
        assert fig.data[n].name == "Leg target"



class TestSodiumRate:
    def test_every_leg_gets_its_own_rate(self, alpine_fuel, palette):
        fig = charts.sodium_rate(alpine_fuel, palette)
        for got, leg in zip(fig.data[0].y, alpine_fuel.legs):
            assert float(got) == pytest.approx(leg.sodium_mg_per_hour, abs=0.1)

    def test_the_band_is_drawn_behind_the_bars_and_labelled(self, alpine_fuel, palette):
        fig = charts.sodium_rate(alpine_fuel, palette)
        low, high = alpine_fuel.targets.sodium_band
        bands = [s for s in fig.layout.shapes if s.type == "rect"]
        assert len(bands) == 1
        assert bands[0].y0 == pytest.approx(low)
        assert bands[0].y1 == pytest.approx(high)
        assert bands[0].layer == "below"
        text = " ".join(a.text for a in fig.layout.annotations)
        assert "{:.0f}".format(low) in text and "{:.0f}".format(high) in text

    def test_every_bar_takes_the_same_hue(self, alpine_fuel, palette):
        """Colour follows the entity, and every leg is the same kind of
        entity. Painting the out-of-band ones red would be colour by value."""
        fig = charts.sodium_rate(alpine_fuel, palette)
        assert fig.data[0].marker.color == palette.series_1

    def test_a_leg_outside_the_band_says_so_in_words(self, alpine_fuel, palette):
        flagged_fuel = replace(
            alpine_fuel,
            targets=replace(alpine_fuel.targets, sodium_band=(600.0, 700.0)),
        )
        fig = charts.sodium_rate(flagged_fuel, palette)
        band = flagged_fuel.targets.sodium_band
        labels = list(fig.data[0].text)
        assert set(labels) - {""}
        for label, leg in zip(labels, flagged_fuel.legs):
            assert label == leg.sodium_flag(band)

    def test_there_is_no_second_axis(self, alpine_fuel, palette):
        """The reason this is a separate figure at all: mg/h could have been
        hung off the carbohydrate stack, and a dual axis is never the answer."""
        for fig in (
            charts.sodium_rate(alpine_fuel, palette),
            charts.fuel_stack(alpine_fuel, palette),
        ):
            axes = [k for k in fig.layout.to_plotly_json() if k.startswith("yaxis")]
            assert axes == ["yaxis"]


class TestPackWeight:
    def test_one_series_and_therefore_no_legend(self, alpine_fuel, alpine_gear,
                                                palette):
        """A single series needs no legend box -- the title names it. A legend
        here would be a key to one thing."""
        fig = charts.pack_weight(alpine_fuel, alpine_gear, palette)
        assert len(fig.data) == 1
        assert not fig.layout.showlegend

    def test_it_starts_at_the_full_pack_weight(self, alpine_fuel, alpine_gear,
                                               palette):
        from legwork_ultra.gear import pack_weight_g

        fig = charts.pack_weight(alpine_fuel, alpine_gear, palette)
        assert float(fig.data[0].y[0]) == pytest.approx(
            pack_weight_g(alpine_fuel.total_weight_g, alpine_gear), abs=0.5
        )

    def test_it_lands_on_the_gear_weight_at_the_finish(self, alpine_fuel,
                                                       alpine_gear, palette):
        """The plan carries exactly what it eats, so the food is gone at the
        line and what is left is the kit."""
        fig = charts.pack_weight(alpine_fuel, alpine_gear, palette)
        assert float(fig.data[0].y[-1]) == pytest.approx(
            alpine_gear.pack_g, abs=0.5
        )

    def test_it_only_ever_falls(self, alpine_fuel, alpine_gear, palette):
        """With no drop bags nothing is added after the start line."""
        fig = charts.pack_weight(alpine_fuel, alpine_gear, palette)
        y = [float(v) for v in fig.data[0].y]
        assert all(b <= a + 1e-6 for a, b in zip(y, y[1:]))

    def test_a_point_at_the_start_and_one_per_leg(self, alpine_fuel, alpine_gear,
                                                 palette):
        fig = charts.pack_weight(alpine_fuel, alpine_gear, palette)
        assert len(fig.data[0].x) == len(alpine_fuel.legs) + 1

    def test_the_axis_starts_at_zero(self, alpine_fuel, alpine_gear, palette):
        """Truncating it would exaggerate the decline: the fall is a real
        proportion of the load and has to read as one."""
        fig = charts.pack_weight(alpine_fuel, alpine_gear, palette)
        assert fig.layout.yaxis.rangemode == "tozero"

    def test_the_gear_floor_is_drawn_and_named(self, alpine_fuel, alpine_gear,
                                               palette):
        """Without the floor the reader has to guess why the line stops
        falling."""
        fig = charts.pack_weight(alpine_fuel, alpine_gear, palette)
        assert fig.layout.shapes
        assert any("gear" in a.text for a in fig.layout.annotations)

    def test_it_works_with_no_gear_list(self, alpine_fuel, palette):
        fig = charts.pack_weight(alpine_fuel, None, palette)
        assert float(fig.data[0].y[-1]) == pytest.approx(0.0, abs=0.5)

    def test_both_palettes_take_their_own_surface(self, alpine_fuel, alpine_gear):
        for p in (theme.LIGHT, theme.DARK):
            fig = charts.pack_weight(alpine_fuel, alpine_gear, p)
            assert fig.layout.paper_bgcolor == p.surface

