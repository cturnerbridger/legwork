"""The HTML assembly: the numbers in the tables and the shape of the page."""
from __future__ import annotations

import dataclasses
from dataclasses import replace
import datetime as dt
from html import escape
import math
import re

import numpy as np
import pytest

from legwork_ultra import report
from legwork_ultra.cli import DEFAULT_CROSSCHECK
from legwork_ultra.conditions import course_weather
from legwork_ultra.crosscheck import models_url
from legwork_ultra.pacing import FatigueCurve, build_plan
from legwork_ultra.report import _hms, _ordinal, build_html, pacing_rows, write_html
from legwork_ultra.route import Route
from legwork_ultra.thermal import STANDARD_LAPSE_C_PER_KM


def _apply_body(js):
    """The source of `applyToCards`, the one function that may fetch."""
    i = js.index("function applyToCards(){")
    return js[i:js.index("\nfunction ", i + 1)]


def _without_apply(js):
    return js.replace(_apply_body(js), "")


class TestOrdinal:
    @pytest.mark.parametrize(
        "n,expected",
        [(1, "1st"), (2, "2nd"), (3, "3rd"), (4, "4th"), (21, "21st"),
         (22, "22nd"), (23, "23rd"), (101, "101st"), (111, "111th")],
    )
    def test_suffixes(self, n, expected):
        assert _ordinal(n) == expected

    @pytest.mark.parametrize("n", [11, 12, 13, 111, 112, 113, 211, 212, 213])
    def test_the_teens_are_all_th(self, n):
        """The case every implementation forgets: 11th, not 11st."""
        assert _ordinal(n).endswith("th")


class TestHms:
    @pytest.mark.parametrize(
        "seconds,expected",
        [(0, "0:00:00"), (61, "0:01:01"), (3600, "1:00:00"),
         (79200, "22:00:00"), (86399, "23:59:59"), (90000, "25:00:00")],
    )
    def test_formats(self, seconds, expected):
        assert _hms(seconds) == expected

    def test_hours_are_not_wrapped_at_a_day(self):
        """An ultra runs past midnight; 25:00:00 is a real finish time."""
        assert _hms(25 * 3600).startswith("25:")

    def test_rounds_rather_than_truncates(self):
        assert _hms(59.6) == "0:01:00"


def _flat_plan(slowdown):
    """A plan over ground with no vertical at all, so the pace of the first and
    last step is the flat pace at the gun and at the finish, measured off the
    plan rather than worked out from the model."""
    n = 2000
    lat = 46.0 + np.arange(n) * (100.0 / 111_195.0)
    route = Route._build(lat, np.full(n, 10.0), np.full(n, 1000.0), 1, "flat")
    return build_plan(route, target_hours=22.0,
                      start_time=dt.datetime(2026, 9, 25, 8, 0),
                      fatigue=FatigueCurve(slowdown))


def _seconds(minutes_seconds):
    m, s = minutes_seconds.split(":")
    return int(m) * 60 + int(s)


class TestFatigueText:
    @pytest.mark.parametrize("slowdown", [0.27, 0.5])
    def test_the_notes_paces_are_the_plans_own_flat_paces(self, slowdown):
        """Both paces are read back out of the note and held against the first
        and last steps of a plan on flat ground. Rounding to the second costs
        at most half a second, and the first step is read a 2,000th of the way
        in, which costs 0.04 s more; one second covers both."""
        plan = _flat_plan(slowdown)
        note = report._fatigue_note(plan)
        got = re.search(r"from (\d+:\d\d)/km on the flat to (\d+:\d\d)/km",
                        note)
        assert got, note
        step_km = plan.route.step[1] / 1000.0
        at_gun = plan.cumulative_seconds[1] / step_km
        at_finish = ((plan.cumulative_seconds[-1] - plan.cumulative_seconds[-2])
                     / (plan.route.step[-1] / 1000.0))
        assert _seconds(got.group(1)) == pytest.approx(at_gun, abs=1.0)
        assert _seconds(got.group(2)) == pytest.approx(at_finish, abs=1.0)

    def test_the_note_at_the_default_says_the_setting_and_both_paces(
        self, alpine_plan
    ):
        note = report._fatigue_note(alpine_plan)
        assert ("You slow down on purpose: the same ground takes 27% longer "
                "at the finish than at the start, from 5:22/km on the flat to "
                "6:49/km. That puts more ground in the early hours without "
                "changing the total. 27% is a setting (<code>--fatigue</code>"
                "), not a measurement of you; the notes at the end say where "
                "it comes from.") in note
        assert note.startswith("<p class=note>") and note.endswith("</p>")

    def test_the_note_quotes_the_setting_as_it_was_typed(self, alpine_plan):
        note = report._fatigue_note(
            replace(alpine_plan, fatigue=FatigueCurve(0.075)))
        assert "takes 7.5% longer" in note and "7.5% is a setting" in note

    def test_fatigue_off_says_so_and_quotes_no_pace(self, alpine_plan):
        off = replace(alpine_plan, fatigue=FatigueCurve(0.0))
        assert report._fatigue_note(off) == (
            "<p class=note>Fatigue is off: the same ground takes the same "
            "time all day.</p>")

    @pytest.mark.parametrize("slowdown,expected", [
        (0.27, " and slowed by the same fatigue setting"), (0.0, "")])
    def test_the_caption_clause_is_left_out_at_zero(
        self, alpine_plan, slowdown, expected
    ):
        plan = replace(alpine_plan, fatigue=FatigueCurve(slowdown))
        assert report._fatigue_ghost_clause(plan) == expected

    @pytest.mark.parametrize("slowdown,expected", [
        (0.27, " Fatigue set to 27%."), (0.0, " Fatigue set to 0%."),
        (0.35, " Fatigue set to 35%.")])
    def test_the_footer_prints_the_setting_at_every_setting(
        self, alpine_plan, slowdown, expected
    ):
        plan = replace(alpine_plan, fatigue=FatigueCurve(slowdown))
        assert report._fatigue_footer(plan) == expected


class TestFatigueInTheReport:
    def test_the_plan_card_carries_the_new_note_and_not_the_old(self, html):
        assert has(html, "27% is a setting")
        assert not has(html, "an assumed fatigue curve")

    def test_the_ghost_card_says_tobler_is_slowed_too(self, html):
        assert has(html, "scaled to the same 22 hours and slowed by the same "
                         "fatigue setting. Where they agree")

    def test_the_footer_says_it_after_the_coordinates_and_before_the_sodium(
        self, full_html
    ):
        """The footer is where the report prints what it actually used."""
        footer = full_html[full_html.index("<footer>"):]
        coords = footer.index("&deg;E.")
        fatigue = footer.index(" Fatigue set to 27%.")
        sodium = footer.index(" Sodium solved to a")
        assert coords < fatigue < sodium


class TestFatigueMethod:
    @pytest.mark.parametrize("slowdown,verdict", [
        (0.27, "sits inside"),
        (0.14, "sits inside"),
        (0.97, "sits inside"),
        (0.10, "is below"),
        (0.98, "is above"),
    ])
    def test_it_says_where_the_setting_sits_against_the_studies(
        self, alpine_plan, slowdown, verdict
    ):
        """Computed, not written: the ends belong to the range, so 14% and 97%
        sit inside it."""
        text = report._fatigue_method(
            replace(alpine_plan, fatigue=FatigueCurve(slowdown)))
        pct = "{:g}".format(slowdown * 100.0)
        assert "{}% {} what two studies measured:".format(pct, verdict) in text

    def test_at_the_default_it_opens_with_the_title_and_the_straight_line(
        self, alpine_plan
    ):
        text = report._fatigue_method(alpine_plan)
        assert text.startswith(
            "<dt class=flag>The fatigue setting is borrowed from other "
            "races.</dt>")
        assert ("The same ground takes 27% longer at the finish than at the "
                "start. The slowing is a straight line from the gun, and it's "
                "the same on climbs, descents and flat. Nothing here can fit "
                "it to you, because the results files only have finish "
                "times.") in text

    def test_off_gets_its_own_title_and_no_longer_claims_a_percentage(
        self, alpine_plan
    ):
        text = report._fatigue_method(
            replace(alpine_plan, fatigue=FatigueCurve(0.0)))
        assert text.startswith("<dt class=flag>Fatigue is off.</dt>")
        assert ("The same ground takes the same time all day. That is below "
                "what two studies measured:") in text
        assert "longer at the finish" not in text

    @pytest.mark.parametrize("slowdown", [0.0, 0.27, 0.98])
    def test_the_evidence_and_the_caveats_are_the_same_at_every_setting(
        self, alpine_plan, slowdown
    ):
        text = report._fatigue_method(
            replace(alpine_plan, fatigue=FatigueCurve(slowdown)))
        assert ("GPS tracks of 15 runners on a shortened UTMB (Kerherv&eacute;"
                " and others, 2015) show speed falling from the first tenth "
                "of the race: about 14% slower on climbs and 34% on the "
                "flat.") in text
        assert ("Checkpoint splits from UTMB, CCC and Javelina (Genitrini and "
                "others, 2022) show the ten fastest men slowing by about 43%, "
                "and the whole field by more.") in text
        assert ("Both studies count time standing still as slowing, but this "
                "plan is moving time only, so both overstate how much the "
                "plan should slow. Not modelled: a delayed start to the "
                "slowing, a finishing sprint, darkness, and different rates "
                "by terrain.") in text
        assert text.count("<li>") == 2 and text.count("</dd>") == 1



class TestPacingRows:
    def test_one_row_per_segment(self, alpine_plan, alpine_dark):
        assert len(pacing_rows(alpine_plan, alpine_dark)) == len(alpine_plan.segments)

    def test_distances_sum_to_the_course(self, alpine_plan, alpine_dark):
        rows = pacing_rows(alpine_plan, alpine_dark)
        total = sum(r["km"] for r in rows)
        assert total == pytest.approx(alpine_plan.route.dist[-1] / 1000.0, abs=0.01)

    def test_vertical_sums_to_the_course(self, alpine_plan, alpine_dark):
        rows = pacing_rows(alpine_plan, alpine_dark)
        assert sum(r["ascent"] for r in rows) == pytest.approx(
            alpine_plan.route.total_ascent, abs=1.0
        )
        assert sum(r["descent"] for r in rows) == pytest.approx(
            alpine_plan.route.total_descent, abs=1.0
        )

    def test_spans_are_contiguous(self, alpine_plan, alpine_dark):
        rows = pacing_rows(alpine_plan, alpine_dark)
        for first, second in zip(rows, rows[1:]):
            assert first["span"].split(" - ")[1] == second["span"].split(" - ")[0]

    def test_torch_is_one_of_three_states(self, alpine_plan, alpine_dark):
        states = {r["torch"] for r in pacing_rows(alpine_plan, alpine_dark)}
        assert states <= {"yes", "part", "no"}

    def test_the_first_hour_of_an_0800_start_needs_no_torch(
        self, alpine_plan, alpine_dark
    ):
        assert pacing_rows(alpine_plan, alpine_dark)[0]["torch"] == "no"

    def test_the_night_hours_need_one(self, alpine_plan, alpine_dark):
        rows = pacing_rows(alpine_plan, alpine_dark)
        assert sum(1 for r in rows if r["torch"] == "yes") >= 8

    def test_torch_states_are_contiguous_across_the_night(
        self, alpine_plan, alpine_dark
    ):
        """Darkness falls once and lifts once, so the lit hours are one block."""
        lit = [r["torch"] != "no" for r in pacing_rows(alpine_plan, alpine_dark)]
        runs = sum(1 for a, b in zip(lit, lit[1:]) if a != b)
        assert runs <= 2

    def test_no_torch_when_darkness_is_empty(self, alpine_plan):
        rows = pacing_rows(alpine_plan, [])
        assert all(r["torch"] == "no" for r in rows)


def has(html: str, needle: str) -> bool:
    """Substring test that yields a bool.

    Asserting `needle in html` directly would hand pytest a five-megabyte
    operand to render if it ever failed, which hangs the run rather than
    reporting it.
    """
    return needle in html


#: Every `{{NAME}}` the page template carries, read from the template itself.
PLACEHOLDERS = tuple(sorted(set(re.findall(r"\{\{[A-Z]+\}\}", report._SHELL))))


def unfilled(html: str) -> list[str]:
    """The placeholders still in the page, by name.

    Not any `{{`: the plotly.js that plotly 7.2 bundles (4.1.1) carries `{{`
    in its own minified code, so a bare `{{` failed there with every
    placeholder filled.
    """
    assert PLACEHOLDERS, "the page template has no placeholders to check"
    return [p for p in PLACEHOLDERS if has(html, p)]


@pytest.fixture(scope="module")
def html(alpine_route, alpine_plan, alpine_climbs, alpine_fields, alpine_dark):
    """The whole report. Built once: it embeds 4.5 MB of plotly.js."""
    return build_html(alpine_route, alpine_plan, alpine_climbs, alpine_fields, alpine_dark)


class TestBuildHtml:
    def test_every_placeholder_is_filled(self, html):
        assert not unfilled(html)

    def test_the_theme_choice_is_kept_under_legworks_own_name(self, html):
        """The key was 'aut-mode', a leftover from the race this began as."""
        assert has(html, "localStorage.getItem('legwork-mode')")
        assert has(html, "localStorage.setItem('legwork-mode',next)")
        assert not has(html, "aut-mode")

    def test_it_is_a_complete_document(self, html):
        assert html.startswith("<!DOCTYPE html>")
        assert html.rstrip().endswith("</html>")

    def test_nothing_is_fetched_at_run_time(self, html):
        """Self-contained: plotly.js and the CSS are inlined, so the file
        works from a thumb drive on a mountain with no signal."""
        assert not has(html, "<script src=")
        assert not has(html, "<link rel=\"stylesheet\"")
        assert len(html) > 4_000_000

    def test_every_figure_has_a_div(self, html):
        for div_id in ("fig-elevation", "fig-map", "fig-strips", "fig-climbs",
                       "fig-gradient", "fig-ghost"):
            assert has(html, "id={}>".format(div_id)), div_id

    def test_every_div_has_both_palettes(self, html):
        """Dark mode is selected, not flipped: each figure ships twice."""
        ids = set(re.findall(r"id=(fig-[\w-]+)>", html))
        assert ids
        for div_id in ids:
            assert has(html, '"{}":{{"light":'.format(div_id)), div_id
            assert has(html, '"dark":'), div_id

    def test_a_field_chart_per_edition(self, html, alpine_fields):
        for year in alpine_fields:
            assert has(html, "id=fig-field-{}>".format(year)), year

    def test_the_short_course_year_is_labelled_not_compared(
        self, html, alpine_fields
    ):
        """Pooling the years would call a mid-pack time back-of-pack."""
        assert has(html, "80 km")
        assert has(html, "not for comparison")

    def test_the_reverse_engineered_parameters_are_labelled(self, html):
        assert has(html.lower(), "reverse-engineered")

    def test_the_fatigue_setting_is_labelled_as_borrowed(self, html):
        """The old test looked for the word "assumption", which a curve nobody
        could fit deserved. A setting taken from other races needs its evidence
        said instead, wherever it appears."""
        assert has(html, "The fatigue setting is borrowed from other races.")
        assert not has(html, "The fatigue curve is an assumption.")

    def test_raw_and_smoothed_ascent_are_both_stated(self, html, alpine_route):
        assert has(html, "{:,.0f}".format(alpine_route.total_ascent))
        assert has(html, "{:,.0f}".format(alpine_route.total_ascent_raw))

    def test_the_footer_coordinates_come_from_the_route(self, html, alpine_route):
        assert has(html, "{:.3f}".format(float(alpine_route.lat[0])))

    def test_the_pacing_table_has_a_row_per_hour(self, html, alpine_plan):
        """Rows carry a torch class, so count the opening tag, not "<tr>"."""
        body = html.split("</table>")[0]
        # header + one per hour + the totals row
        assert body.count("<tr") == len(alpine_plan.segments) + 2

    def test_the_totals_row_reconciles_with_the_course(self, html, alpine_route):
        body = html.split("</table>")[0]
        totals = body.split('<tr class=tot>')[1]
        assert has(totals, "{:.1f} km".format(alpine_route.dist[-1] / 1000.0))
        assert has(totals, "{:,.0f} m".format(alpine_route.total_ascent))

    def test_the_theme_toggle_is_present(self, html):
        assert has(html, "Dark mode") or has(html, "Light mode")

    def test_local_storage_access_is_guarded(self):
        """A private window throws on localStorage; the page must still render.

        Checked against the page's own script rather than the document, which
        also contains plotly.js and its unrelated storage calls.
        """
        js = report._JS
        assert "localStorage" in js
        for match in re.finditer(r"localStorage", js):
            window = js[max(0, match.start() - 300):match.start()]
            assert "try" in window, js[match.start() - 80:match.start() + 60]


class TestWriteHtml:
    def test_writes_and_returns_the_path(self, tmp_path, html):
        out = write_html(tmp_path / "report.html", html)
        assert out.exists()
        assert out.read_text(encoding="utf-8") == html

    def test_accepts_a_string_path(self, tmp_path, html):
        out = write_html(str(tmp_path / "s.html"), html)
        assert out.exists()

    def test_is_written_as_utf8(self, tmp_path, html):
        out = write_html(tmp_path / "u.html", html)
        assert out.read_bytes().decode("utf-8")


@pytest.fixture(scope="module")
def full_html(alpine_route, alpine_plan, alpine_climbs, alpine_fields, alpine_dark,
              alpine_stations, alpine_fuel, alpine_gear, alpine_grid):
    """The same report with the aid stations, the fuelling plan and the kit."""
    return build_html(alpine_route, alpine_plan, alpine_climbs, alpine_fields,
                      alpine_dark, stations=alpine_stations, fuel=alpine_fuel,
                      gear=alpine_gear, grid=alpine_grid)


class TestStationsAndFuelAreOptional:
    """Both arguments default to None, and the cards simply do not appear.

    A course file with no waypoints still has to produce the whole pacing
    report, and so does a run with no product table. No race is obliged to
    publish everything this one does.
    """

    def test_the_plain_report_has_no_station_card(self, html):
        assert not has(html, "<h2>Aid stations</h2>")

    def test_the_plain_report_has_no_fuelling_cards(self, html):
        assert not has(html, "What is on the shelf")
        assert not has(html, "The drop bags")
        assert not has(html, "What leaves the start line")
        assert not has(html, "id=fig-fuel>")
        assert not has(html, "id=fig-sodium>")

    def test_the_full_report_is_still_one_complete_document(self, full_html):
        assert full_html.startswith("<!DOCTYPE html>")
        assert full_html.rstrip().endswith("</html>")
        assert not unfilled(full_html)

    def test_the_new_figures_ship_in_both_palettes_like_the_rest(
        self, full_html
    ):
        ids = set(re.findall(r"id=(fig-[\w-]+)>", full_html))
        assert {"fig-fuel", "fig-sodium"} <= ids
        for div_id in ids:
            assert has(full_html, '"{}":{{"light":'.format(div_id)), div_id

    def test_nothing_new_is_fetched_at_run_time(self, full_html):
        assert not has(full_html, "<script src=")


class TestFuelTiles:
    def test_the_hero_gains_a_food_tile(self, full_html, alpine_fuel):
        assert has(full_html, "Food carried")
        assert has(
            full_html, "{:.1f} kg".format(alpine_fuel.total_weight_g / 1000.0)
        )

    def test_the_longest_gap_is_a_tile(self, full_html):
        assert has(full_html, "Longest gap")

    def test_the_plain_report_has_neither(self, html):
        assert not has(html, "Food carried")
        assert not has(html, "Longest gap")


class TestStationCard:
    def test_every_station_is_named(self, full_html, alpine_stations):
        for st in alpine_stations:
            assert has(full_html, st.name), st.name

    def test_the_moving_time_caveat_sits_beside_the_etas(self, full_html):
        """The ETAs are stop-free, so a cut-off margin read off them is a
        margin you do not have."""
        assert has(full_html, "Every ETA is moving time")

    def test_the_gate_token_is_not_repeated_as_a_capability(
        self, alpine_stations
    ):
        """It has a cut-off column of its own; saying it twice says nothing."""
        assert "Gate" not in report._station_table_html(alpine_stations)

    def test_the_published_cut_offs_are_shown(self, full_html, alpine_stations):
        gated = [st for st in alpine_stations if st.gate is not None]
        assert gated
        for st in gated:
            assert has(full_html, st.gate.strftime("%a %H:%M")), st.name


#: Markup, an attribute quote, an ampersand and a script close in one name.
#: Station names come from GPX waypoints downloaded from race websites, so
#: the report has to treat every name it is handed as text.
HOSTILE = '<i id=pwn>"&</script>'


@pytest.fixture(scope="module")
def hostile_html(alpine_route, alpine_plan, alpine_climbs, alpine_fields,
                 alpine_dark, alpine_stations, alpine_products, alpine_gear):
    """The full report with the hostile name on every station, every product
    and one optional pack item, so the gear checkbox carries it too. Every
    station also carries it as a capability, since an unknown token in a
    waypoint comment is kept as written, and leg 1 has a nudge, whose words
    name the product."""
    from legwork_ultra.aidstations import FOOD, derive_legs
    from legwork_ultra.cli import NO_HANDOVER
    from legwork_ultra.gear import GearItem, GearList
    from legwork_ultra.grid import solve_grid
    from legwork_ultra.nutrition import FuelTargets, LegOverride, build_fuel_plan

    stations = [replace(st, name=st.name + HOSTILE,
                        capabilities=st.capabilities | {HOSTILE})
                for st in alpine_stations]
    products = [replace(p, name=p.name + HOSTILE) for p in alpine_products]
    gear = GearList(alpine_gear.items + (GearItem(HOSTILE, 100.0, "pack", False),))
    legs = derive_legs(alpine_route, stations, FOOD, plan=alpine_plan,
                       dark=alpine_dark)
    carry = derive_legs(alpine_route, stations, NO_HANDOVER, plan=alpine_plan,
                        dark=alpine_dark)
    bar = next(k for k, p in enumerate(products) if p.category == "bar")
    nudges = tuple(1 if k == bar else 0 for k in range(len(products)))
    overrides = {legs[0].index: LegOverride(nudges=nudges)}
    fuel = build_fuel_plan(legs, products, carry_legs=carry, dark=alpine_dark,
                           overrides=overrides)
    assert fuel.legs[0].nudge_words
    grid = solve_grid(legs, products, FuelTargets(), dark=alpine_dark,
                      overrides=overrides)
    return build_html(alpine_route, alpine_plan, alpine_climbs, alpine_fields,
                      alpine_dark, stations=stations, fuel=fuel, gear=gear,
                      grid=grid)


class TestNamesAreText:
    def test_no_name_becomes_markup_in_the_page(self, hostile_html):
        outside = re.sub(r"<script>.*?</script>", "", hostile_html, flags=re.S)
        assert "<i id=pwn>" not in outside
        assert "&lt;i id=pwn&gt;" in outside

    def test_no_name_closes_a_script_early(self, hostile_html, full_html):
        assert hostile_html.count("</script>") == full_html.count("</script>")

    def test_a_quote_in_a_gear_name_stays_inside_its_attribute(
        self, hostile_html
    ):
        assert 'value="{}"'.format(escape(HOSTILE)) in hostile_html


class TestLegTable:
    def test_the_legs_add_up_to_the_whole_course(self, alpine_legs, alpine_route):
        """A leg partition that loses a kilometre loses it out of the plan."""
        table = report._leg_table_html(alpine_legs)
        assert "{:.1f} km".format(alpine_route.dist[-1] / 1000.0) in table
        assert "{:,.0f} m".format(alpine_route.total_ascent) in table

    def test_one_row_per_leg_plus_a_total(self, alpine_legs):
        table = report._leg_table_html(alpine_legs)
        assert table.count("<tr><td class=hr>") == len(alpine_legs)
        assert "All legs" in table


class TestFuelTable:
    def test_one_row_per_leg_plus_the_race(self, alpine_fuel):
        table = report._fuel_table_html(alpine_fuel)
        assert table.count("<td class=hr>") == len(alpine_fuel.legs)
        assert "Whole race" in table

    def test_the_caffeine_column_is_a_running_total(self, alpine_fuel):
        """A dose only means anything against what is already on board."""
        if alpine_fuel.total_caffeine_mg == 0:
            from legwork_ultra.nutrition import FuelPlan, LegFuel, Product
            caff_prod = Product("Gel, caffeine", 40, 90, 23, 16, 30, "gel")
            lf = LegFuel(
                leg=alpine_fuel.legs[0].leg,
                products=(caff_prod,),
                counts=(1,),
                target_carbs=23.0,
            )
            alpine_fuel = FuelPlan(
                legs=(lf,),
                products=lf.products,
                targets=alpine_fuel.targets,
            )
        table = report._fuel_table_html(alpine_fuel)
        assert alpine_fuel.total_caffeine_mg > 0
        assert "of {:.0f} mg".format(alpine_fuel.total_caffeine_mg) in table

    def test_a_leg_outside_the_sodium_band_is_flagged_in_words(self, alpine_fuel):
        """Recolouring the bar would be colour by value on a categorical
        entity; the word says which way it is out."""
        flagged_fuel = replace(
            alpine_fuel,
            targets=replace(alpine_fuel.targets, sodium_band=(600.0, 700.0)),
        )
        table = report._fuel_table_html(flagged_fuel)
        assert flagged_fuel.flagged_legs
        assert "<span class=warn>" in table

    def test_the_allocation_is_spelled_out_per_leg(self, alpine_fuel):
        table = report._fuel_table_html(alpine_fuel)
        for product, _n in alpine_fuel.legs[0].items:
            assert product.name in table


class TestFluidReporting:
    def test_the_leg_table_carries_a_fluid_column(self, full_html):
        assert has(full_html, "<th class=n>Fluid</th>")

    def test_the_over_concentrated_leg_is_named_in_words(self, full_html):
        """Colour follows the entity, never its value -- so this is a word."""
        assert has(full_html, "<span class=warn>strong</span>")

    def test_the_method_states_the_fluid_boundary(self, full_html):
        assert has(full_html, "Fluid is reported, never prescribed.")
        assert has(full_html, "400 to 800 ml")

    def test_the_method_states_the_credit_is_a_dial(self, full_html):
        assert has(full_html, "Station food is a dial, not a constant.")


@pytest.fixture(scope="module")
def html_for_shelf(alpine_route, alpine_plan, alpine_climbs, alpine_fields, alpine_dark,
                   alpine_legs, alpine_carry_legs):
    """The report fuelled from a shelf of the test's choosing."""
    from legwork_ultra.nutrition import build_fuel_plan

    def build(shelf):
        fuel = build_fuel_plan(alpine_legs, shelf, carry_legs=alpine_carry_legs,
                               dark=alpine_dark)
        return build_html(alpine_route, alpine_plan, alpine_climbs, alpine_fields,
                          alpine_dark, fuel=fuel)
    return build


class TestTheSodiumCard:
    """The card credits what the shelf carries for sodium alone, by name.

    It used to name the electrolyte sachet as a literal, which was true of one
    shelf. When the runner swapped the sachet for a swallowed capsule, the
    sentence would have gone on crediting a product no longer in the pack.
    """

    def test_it_credits_every_electrolyte_the_shelf_carries(
        self, html_for_shelf, alpine_products
    ):
        shelf = [replace(p, name="Salt capsule") if p.is_electrolyte else p
                 for p in alpine_products]
        salt = next(p for p in shelf if p.is_electrolyte)
        html = html_for_shelf(shelf + [replace(salt, name="Fizz tab")])
        assert has(html, "What makes it work is the Salt capsule and the "
                         "Fizz tab: every other sodium source comes with carbs")

    def test_a_shelf_without_one_credits_nothing(
        self, html_for_shelf, alpine_products
    ):
        html = html_for_shelf([p for p in alpine_products if not p.is_electrolyte])
        assert has(html, "Sodium, solved within a band")
        assert not has(html, "makes it work")


class TestCarryTable:
    def test_the_bags_cover_every_leg_exactly_once(self, alpine_fuel):
        """A bag that goes missing has to cost exactly the legs listed."""
        covered = sorted(n for load in alpine_fuel.carry for n in load.covers)
        assert covered == [lf.leg.index for lf in alpine_fuel.legs]

    def test_the_bag_weights_sum_to_the_race_total(self, alpine_fuel):
        total = sum(load.weight_g for load in alpine_fuel.carry)
        assert total == pytest.approx(alpine_fuel.total_weight_g)
        assert "{:,.0f} g".format(total) in report._carry_table_html(alpine_fuel)

    def test_a_row_per_bag_plus_a_total(self, alpine_fuel):
        table = report._carry_table_html(alpine_fuel)
        assert table.count("<tr><td class=hr>") == len(alpine_fuel.carry)
        assert "All bags" in table


class TestStartLineTable:
    def test_one_row_per_product_and_a_total(self, alpine_fuel):
        table = report._start_line_table_html(alpine_fuel)
        load = alpine_fuel.carry[0]
        assert table.count("<tr><td class=hr>") == len(load.items)
        assert "Everything" in table

    def test_every_product_carried_is_named(self, alpine_fuel):
        table = report._start_line_table_html(alpine_fuel)
        for product, _n in alpine_fuel.carry[0].items:
            assert product.name in table

    def test_the_weight_is_the_race_total(self, alpine_fuel):
        """The whole point of the number: 2.6 kg of food, all of it at km 0."""
        table = report._start_line_table_html(alpine_fuel)
        assert "{:,.0f} g".format(alpine_fuel.total_weight_g) in table

    def test_the_units_are_the_race_total(self, alpine_fuel):
        table = report._start_line_table_html(alpine_fuel)
        assert str(alpine_fuel.total_units) in table


class TestTheStartLineCard:
    def test_the_card_replaces_the_drop_bag_card(self, full_html):
        assert has(full_html, "What leaves the start line")
        assert not has(full_html, "<h2>The drop bags</h2>")

    def test_it_says_crew_access_is_not_a_handover_of_food(self, full_html):
        """The card has to answer the question the station table raises, or a
        reader sees `Crew` four times and infers bags again."""
        assert has(full_html, "Crew access is a fact about the race")

    def test_the_method_records_the_premise_it_dropped(self, full_html):
        """The card states what is true now. The method section is where this
        repo keeps what it used to infer and stopped inferring, which is the
        part a future session needs in order not to re-add the bags."""
        assert has(full_html, "Crew access is not a drop bag.")

    def test_the_drop_bag_card_comes_back_when_there_are_bags(
        self, alpine_route, alpine_plan, alpine_climbs, alpine_fields, alpine_dark,
        alpine_stations, alpine_crew_fuel
    ):
        html = build_html(alpine_route, alpine_plan, alpine_climbs, alpine_fields,
                          alpine_dark, stations=alpine_stations,
                          fuel=alpine_crew_fuel)
        assert has(html, "<h2>The drop bags</h2>")
        assert not has(html, "What leaves the start line")


class TestFuelMethod:
    def test_there_is_nothing_to_say_without_a_plan(self):
        assert report._fuel_method(None) == ""

    def test_the_carbohydrate_rate_is_flagged_as_a_choice(self, full_html):
        assert has(full_html, "The carbohydrate target is a rate you picked")

    def test_the_exact_solve_names_the_cost_function_as_the_assumption(
        self, full_html
    ):
        """The arithmetic is not the weak part; the prices are."""
        assert has(full_html, "the cost function is the")

    def test_sodium_is_solved_to_a_band_never_to_a_number(self, full_html):
        assert has(full_html, "Sodium is solved to a band, never to a number")

    def test_caffeine_is_placed_by_the_clock(self, full_html):
        assert has(full_html, "Caffeine is placed by the clock")

    def test_the_pack_weight_says_what_is_not_in_it(self, full_html):
        assert has(full_html, "Pack weight is food plus pack gear")

    def test_the_time_gates_are_shown_and_never_checked(self, full_html):
        assert has(full_html, "Time gates are shown, never checked")

    def test_the_per_product_cap_is_disclosed_as_a_late_addition(
        self, full_html
    ):
        """It is not in the design doc. Without it the first leg came back as
        eight identical bars, which fits the target and is not a plan."""
        assert has(full_html, "was not in the design")


class TestAdvertisedAscent:
    """The advertised figure is compared, not asserted.

    On the previous course file 6,050 m fell between the smoothed and raw
    totals. On this one it is above both. A sentence stating the old
    relationship would now be wrong, and wrong again on the next file.
    """

    def test_a_figure_between_the_two_says_so(self):
        assert "falls between" in report._advertised_note(5806, 5972, 5900)

    def test_a_figure_above_both_says_by_how_much(self):
        note = report._advertised_note(5806.0, 5972.0, 6050.0)
        assert "above both" in note
        assert "244 m" in note and "78 m" in note

    def test_a_figure_below_both_says_by_how_much(self):
        note = report._advertised_note(5806.0, 5972.0, 5000.0)
        assert "below both" in note
        assert "806 m" in note and "972 m" in note

    def test_which_measurement_is_larger_does_not_pick_the_branch(self):
        """Smoothed is normally the smaller of the two, but no course file is
        obliged to make it so."""
        assert (report._advertised_note(5972, 5806, 5900)
                == report._advertised_note(5806, 5972, 5900))
        assert "above both" in report._advertised_note(5972, 5806, 6050)
        assert "below both" in report._advertised_note(5972, 5806, 5000)

    def test_the_footer_states_the_relationship_it_computed(
        self, alpine_route, alpine_plan, alpine_climbs, alpine_fields, alpine_dark
    ):
        adv_km, adv_m = 96.0, 6800.0
        out = build_html(
            alpine_route, alpine_plan, alpine_climbs, alpine_fields, alpine_dark,
            advertised_km=adv_km, advertised_ascent_m=adv_m,
        )
        note = report._advertised_note(
            alpine_route.total_ascent, alpine_route.total_ascent_raw, adv_m,
        )
        assert has(out, note)
        assert has(out, "96 km and 6,800 m")

    def test_the_footer_omits_advertised_figures_when_not_supplied(self, html):
        assert not has(html, "The organisers advertise")

    def test_the_summit_is_measured_rather_than_written_down(
        self, html, alpine_route
    ):
        assert has(html, "{:,.0f} m".format(float(alpine_route.ele.max())))


class TestTheCaffeineCard:
    def test_the_two_spikes_are_named_with_their_clock_times(self, full_html):
        assert has(full_html, "Two caffeine spikes")
        assert has(full_html, "Fri 19:06")
        assert has(full_html, "Sat 03:15")

    def test_the_time_is_the_instruction_and_the_leg_is_advisory(
        self, full_html
    ):
        """Every other ETA here is stop-free. The spike is the one thing that
        is not, and the card has to say which column to obey."""
        assert has(full_html, "the time is the instruction")

    def test_the_onset_lag_is_stated_as_an_assumption(self, full_html):
        assert has(full_html, "45 minutes")

    def test_the_achieved_milligrams_are_shown_not_the_target(
        self, full_html, alpine_fuel
    ):
        assert has(full_html, "{:.0f} mg".format(alpine_fuel.total_caffeine_mg))
        assert has(full_html, "of a 400 mg")

    def test_a_clean_shelf_reports_no_deviation(self, full_html):
        assert not has(full_html, "falls outside your spikes")

    def test_the_plain_report_has_no_caffeine_card(self, html):
        assert not has(html, "Two caffeine spikes")

    def test_the_method_states_the_new_caffeine_rule(self, full_html):
        assert has(full_html, "Caffeine is placed by the clock")
        assert not has(full_html, "at least 50% in darkness")


class TestGearCard:
    def test_the_kit_is_grouped_by_where_it_is(self, alpine_gear):
        table = report._gear_table_html(alpine_gear)
        for heading in ("In the pack", "Worn", "In hand"):
            assert heading in table

    def test_a_row_per_item_plus_a_total_per_group(self, alpine_gear):
        table = report._gear_table_html(alpine_gear)
        assert table.count("<tr><td class=hr>") == len(alpine_gear)

    def test_the_optional_grams_are_marked_as_such(self, alpine_gear):
        """`mandatory` carries no weight of its own. It exists so it is obvious
        at a glance which grams are arguable."""
        table = report._gear_table_html(alpine_gear)
        assert alpine_gear.optional_g > 0
        assert "{:,.0f} g".format(alpine_gear.optional_g) in table

    def test_the_card_says_what_the_number_excludes(self, full_html):
        assert has(full_html, "The kit, and what it weighs")
        assert has(full_html, "fluid is not in it")

    def test_the_tile_is_the_pack_weight_at_km_zero(self, full_html, alpine_fuel,
                                                    alpine_gear):
        from legwork_ultra.gear import pack_weight_g

        assert has(full_html, "On your back at km 0")
        assert has(full_html, "{:.1f} kg".format(
            pack_weight_g(alpine_fuel.total_weight_g, alpine_gear) / 1000.0))

    def test_the_longest_carry_tile_is_reworded(self, full_html):
        """Every leg is now carried from the start, so "longest carry" would
        describe the whole race. The tile measures the longest gap between food
        stations, and now says so."""
        assert has(full_html, "Longest gap")
        assert not has(full_html, "Longest carry")

    def test_the_figure_ships_in_both_palettes(self, full_html):
        assert has(full_html, "id=fig-pack>")
        assert has(full_html, '"fig-pack":{"light":')

    def test_the_plain_report_has_no_gear_card(self, html):
        assert not has(html, "The kit, and what it weighs")
        assert not has(html, "id=fig-pack>")

    def test_the_method_states_the_exclusion(self, full_html):
        assert has(full_html, "Pack weight is food plus pack gear")


class TestTheColumnContract:
    def test_every_live_column_is_a_header_in_the_fuel_table(self, alpine_fuel):
        """The retune script finds its columns by header text, so this dict is
        the contract. A renamed column has to fail here rather than leave a
        slider that moves and changes nothing.

        If a label below is not in the table -- because an earlier phase named
        or placed that column differently -- delete the entry and state the
        consequence: that column then shows the plan's value rather than the
        dial's, and the dial's belongs in the card's summary line.
        """
        table = report._fuel_table_html(alpine_fuel)
        for field, label in report.LIVE_COLUMNS.items():
            assert "<th class=n>" + label in table \
                or "<th>" + label in table, field

    def test_the_table_is_addressable(self, alpine_fuel):
        assert "<table id=fuel-table>" in report._fuel_table_html(alpine_fuel)

    def test_each_label_matches_exactly_one_column(self, alpine_fuel):
        """`indexOf(label) === 0` in the script is a prefix match, so two
        columns starting with the same word would silently pick the first."""
        table = report._fuel_table_html(alpine_fuel)
        for label in report.LIVE_COLUMNS.values():
            assert table.count(">" + label) == 1, label


class TestTheDials:
    def test_three_dials_in_the_order_the_payload_names(self, full_html):
        for key in ("station_carbs_g", "drink_mix_per_leg",
                    "fluid_ml_per_hour"):
            assert has(full_html, "id=dial-" + key)
            assert has(full_html, "id=out-" + key)

    def test_each_slider_is_an_index_over_its_values(self, alpine_fuel,
                                                     alpine_grid, alpine_gear):
        """Index-based, not value-based, so a dial whose ticks are uneven -- an
        off-grid --station-carbs adds one -- still moves a step at a time."""
        card = report._retune_card(alpine_fuel, alpine_grid, alpine_gear)
        assert 'min=0 max=10 step=1' in card

    def test_the_rest_position_is_where_it_opens(self, alpine_fuel, alpine_grid,
                                                alpine_gear):
        card = report._retune_card(alpine_fuel, alpine_grid, alpine_gear)
        rest = list(report.STATION_CARBS_CHOICES).index(
            alpine_fuel.targets.station_carbs_g)
        assert "id=dial-station_carbs_g" in card
        assert "value={}".format(rest) in card

    def test_each_dial_says_what_it_is_for(self, full_html):
        assert has(full_html, "It counts toward the leg that starts there")
        assert has(full_html, "about 500 ml of water")
        assert has(full_html, "What you drink, not what you carry")

    def test_the_card_explains_that_the_answers_are_precomputed(self,
                                                                full_html):
        assert has(full_html, "solved when the report was built")
        assert has(full_html, "the page just looks them up")

    def test_there_is_a_save_button(self, full_html):
        assert has(full_html, "id=save")
        assert has(full_html, "checkpoint.csv")

    def test_the_summary_block_has_a_cell_for_every_live_total(self,
                                                              full_html):
        for cell in ("s-carbs", "s-target", "s-units", "s-weight", "s-kcal",
                     "s-caffeine", "s-fluid", "s-pack"):
            assert has(full_html, "id=" + cell)

    def test_the_method_explains_why_the_page_may_add_up(self, full_html):
        """The one claim a reader has to be able to check for themselves: the
        browser is not optimising anything."""
        assert has(full_html, "The page adds up; it never solves.")
        assert has(full_html, "linear in the counts")

    def test_a_range_input_is_styled(self, full_html):
        """No slider CSS existed before this card. Without it the control
        inherits the browser's chrome and ignores the palette."""
        assert has(full_html, "input[type=range]")
        assert has(full_html, "accent-color")


class TestThePayloadIsInlined:
    def test_it_ships_as_one_variable(self, full_html):
        assert has(full_html, "var RETUNE=")

    def test_it_is_null_when_there_is_nothing_to_retune(self, html):
        assert has(html, "var RETUNE=null")
        assert not has(html, "id=dial-station_carbs_g")

    def test_the_labels_travel_with_the_values(self, alpine_fuel, alpine_grid,
                                              alpine_gear):
        data = report._retune_payload(alpine_fuel, alpine_grid, alpine_gear)
        assert data["dials"][0]["label"] == "Station food"
        assert data["dials"][0]["unit"] == "g per stop"

    def test_only_optional_pack_items_are_offered_for_exclusion(self,
                                                               alpine_fuel,
                                                               alpine_grid,
                                                               alpine_gear):
        """You can only take something out of the pack. A checkbox beside the
        poles would move a number the poles are not in."""
        data = report._retune_payload(alpine_fuel, alpine_grid, alpine_gear)
        offered = set(data["gear"]["optional"])
        assert "Power bank" in offered
        assert "Poles" not in offered
        assert "Race vest" not in offered

    def test_the_pack_floor_is_the_gear_in_the_pack(self, alpine_fuel, alpine_grid,
                                                   alpine_gear):
        data = report._retune_payload(alpine_fuel, alpine_grid, alpine_gear)
        assert data["gear"]["pack_g"] == alpine_gear.pack_g


class TestTheGearCheckboxes:
    def test_optional_pack_items_get_one(self, alpine_gear):
        table = report._gear_table_html(alpine_gear, live=True)
        assert 'value="Power bank"' in table

    def test_mandatory_items_do_not(self, alpine_gear):
        """A checkbox that cannot be unticked is a lie about the choice you
        have."""
        table = report._gear_table_html(alpine_gear, live=True)
        assert 'value="Race vest"' not in table

    def test_the_static_table_has_none_at_all(self, alpine_gear):
        assert "gearbox" not in report._gear_table_html(alpine_gear)


class TestTheRetuneScript:
    def test_it_paints_through_the_one_call_site(self, full_html):
        """Every figure is serialised twice and painted by selection. A second
        Plotly call would be a second mechanism, and the two would disagree the
        first time someone toggled the mode mid-drag."""
        assert full_html.count("Plotly.react") == 1

    def test_it_writes_both_serialisations(self, full_html):
        assert has(full_html, "['light','dark'].forEach")

    def test_it_retunes_all_three_figures(self, full_html):
        for div in ("fig-fuel", "fig-sodium", "fig-pack"):
            assert has(full_html, "FIGS['" + div + "']")

    def test_it_fetches_nothing(self):
        """The report has to open from a phone in a valley with no signal. A
        Blob and a synthetic click produce a file; they do not fetch one.

        Asserted against `_JS`, not the document. plotly.js contains `fetch(`
        twice, `XMLHttpRequest` three times and `new Blob` six times, so on the
        5 MB document the prohibitions would fail on plotly's own code and the
        `new Blob` requirement would pass without us having written a line. The
        lesson: **a needle that already occurs in the inlined bundle makes an
        assertion about our own script impossible in one direction and
        worthless in the other.** Check before asserting on `full_html`.
        """
        js = _without_apply(report._JS)
        for forbidden in ("fetch(", "XMLHttpRequest", "import(",
                          "EventSource", "navigator.sendBeacon"):
            assert forbidden not in js
        assert "new Blob" in report._JS

    def test_its_one_fetch_runs_only_when_served(self):
        """`legwork serve` marks the page as it sends it; the file on
        disk never carries the mark, so the Apply button stays hidden and its
        request is never made. The only fetch in our script is that one, and
        the only way to reach it is through the mark."""
        js = report._JS
        assert js.count("fetch(") == 1
        assert "fetch(" in _apply_body(js)
        assert js.count("applyToCards") == 2  # defined once, wired once
        gate = js.index("if(window.LEGWORK_SERVE){")
        wired = js.index("addEventListener('click',applyToCards)")
        assert gate < wired < js.index("\n  }", gate)

    def test_it_never_evaluates_a_price(self):
        """The cost function lives in Python, in one place."""
        for forbidden in ("weight_penalty", "gel_excess", "savoury_early",
                          "same_product_excess"):
            assert forbidden not in report._JS

    def test_the_saved_format_is_the_one_python_reads(self):
        from legwork_ultra.checkpoint import SCALARS

        for name in SCALARS:
            assert name in report._JS
        assert "'setting,value'" in report._JS
        assert "exclude_gear," in report._JS

    def test_the_script_is_ascii_like_every_other_output_here(self):
        r"""The allocation cell is rebuilt in JavaScript and reads "2 x Clif"
        with a real multiplication sign, written as the escape \u00d7 so the
        source itself stays ASCII."""
        report._JS.encode("ascii")
        assert "\\u00d7" in report._JS

    def test_it_is_inert_without_a_payload(self, html):
        assert has(html, "var RETUNE=null")
        assert has(html, "if(!window.RETUNE){return;}")

    def test_the_fuel_chart_takes_its_series_from_the_payload(self):
        """The script never chooses which products are charted, and the
        trace after the last of them -- the leg targets -- is retuned from
        the grid rather than written with counts."""
        assert "R.series" in report._JS
        assert "data[R.series.length].y" in report._JS
        assert "carbs_g>0" not in report._JS

class TestDeg:
    @pytest.mark.parametrize("value,expected", [
        (3.4, "3"), (-0.4, "0"), (-8.44, "&minus;8"), (float("nan"), "&ndash;"),
    ])
    def test_whole_degrees_with_a_true_minus_sign(self, value, expected):
        """-0.4 rounds to 0, not to a minus zero."""
        assert report._deg(value) == expected


def _late(alpine_plan, alpine_forecast, hour=15):
    """The real forecast with every reading before `hour` on Friday removed."""
    late = dataclasses.replace(alpine_forecast, rows=tuple(
        r for r in alpine_forecast.rows
        if r.time >= dt.datetime(2026, 9, 25, hour)))
    return course_weather(alpine_plan, late, STANDARD_LAPSE_C_PER_KM)


class TestWeatherRows:
    def test_without_a_forecast_the_rows_carry_no_weather(
        self, alpine_plan, alpine_dark
    ):
        assert "air" not in pacing_rows(alpine_plan, alpine_dark)[0]

    def test_the_first_hour_reads_as_measured(
        self, alpine_plan, alpine_dark, alpine_weather
    ):
        r = pacing_rows(alpine_plan, alpine_dark, alpine_weather)[0]
        assert r["air"] == "2 to 7 &deg;C"
        assert r["feels"] == "&minus;1 &deg;C"
        assert r["wind"] == "4 (11) kt NNE"
        assert not r["freezing"].endswith("above")

    def test_an_hour_over_the_freezing_level_says_so_in_words(
        self, alpine_plan, alpine_dark, alpine_weather
    ):
        r = pacing_rows(alpine_plan, alpine_dark, alpine_weather)[3]
        assert r["freezing"] == "1,500 m above"
        assert r["feels"].startswith("&minus;")

    def test_an_hour_the_forecast_misses_is_a_dash(
        self, alpine_plan, alpine_dark, alpine_forecast
    ):
        w = _late(alpine_plan, alpine_forecast)
        r = pacing_rows(alpine_plan, alpine_dark, w)[0]
        assert (r["air"], r["feels"], r["wind"], r["freezing"]) == (
            "&ndash;",) * 4


@pytest.fixture(scope="module")
def weather_html(alpine_route, alpine_plan, alpine_climbs, alpine_fields, alpine_dark,
                 alpine_weather):
    """The plain report with the forecast carried along the course."""
    return build_html(alpine_route, alpine_plan, alpine_climbs, alpine_fields,
                      alpine_dark, weather=alpine_weather)


class TestWeatherInTheReport:
    def test_the_plain_report_has_no_weather(self, html):
        assert not has(html, "id=fig-feels>")
        assert not has(html, "Coldest feels-like")
        assert not has(html, "<th class=n>Feels</th>")
        assert not has(html, "freezing level")

    def test_the_card_sits_between_the_profile_and_the_plan(self, weather_html):
        profile = weather_html.index("id=fig-elevation>")
        feels = weather_html.index("id=fig-feels>")
        plan = weather_html.index("<h2>The plan</h2>")
        assert profile < feels < plan

    def test_the_figure_ships_in_both_palettes(self, weather_html):
        assert has(weather_html, '"fig-feels":{"light":')

    def test_four_columns_follow_torch(self, weather_html):
        assert has(weather_html,
                   "<th>Torch</th><th class=n>Air</th><th class=n>Feels</th>"
                   "<th>Wind</th><th class=n>0&deg;C line</th></tr>")

    def test_the_total_row_still_spans_the_table(self, weather_html):
        assert has(weather_html, "<td colspan=6></td></tr>")

    def test_the_pacing_table_is_still_the_first_table(self, weather_html):
        """The card's note is a paragraph, never a table: other tests read the
        pacing table as whatever precedes the first `</table>`."""
        first = weather_html.split("</table>")[0]
        assert first.count("<th class=n>Feels</th>") == 1

    def test_the_tile_names_the_coldest_point(self, weather_html):
        assert has(weather_html,
                   "<b>&minus;10 &deg;C</b><span>Coldest feels-like</span>"
                   "<small>km 12.7 &middot; 2,772 m &middot; Fri 11:00</small>")

    def test_the_lede_names_the_forecast_and_links_to_it(self, weather_html):
        assert has(weather_html, "The forecast for Alpine Pass at 1,900 m")
        assert has(weather_html, "Issued 21.9. 11:30 UTC.")
        assert has(weather_html, '<a href="https://www.windguru.cz/000000">'
                                 "Live forecast</a>")

    def test_a_link_is_not_a_fetch(self, weather_html):
        assert not has(weather_html, "<script src=")

    def test_the_note_says_what_the_figure_cannot_know(self, weather_html):
        for words in ("6.5 &deg;C per km is an assumption",
                      "upper bound",
                      "not adjusted for exposure",
                      "at or below 10 &deg;C and at or above 4.8 km/h",
                      "no heat index",
                      "15.3 to 15.3 km from the forecast point"):
            assert has(weather_html, words), words

    def test_the_profile_explains_its_dashed_line(self, weather_html):
        assert has(weather_html,
                   "The dashed line is the forecast's freezing level")

    def test_the_plan_explains_its_new_columns(self, weather_html):
        assert has(weather_html, "<b>above</b> means part of the hour")

    def test_the_footer_prints_the_forecast_point(self, weather_html):
        assert has(weather_html,
                   "Forecast for 46.200&deg;N, 7.500&deg;E at 1,900 m, "
                   "carried at 6.5 &deg;C per km.</footer>")


class TestWeatherText:
    def test_text_from_the_file_is_escaped(self, alpine_weather):
        """The name and issue time are pasted text that lands in the page."""
        forecast = dataclasses.replace(alpine_weather.forecast,
                                       name="<b>x</b>", updated="<i>y</i>")
        lede = report._weather_lede(
            dataclasses.replace(alpine_weather, forecast=forecast))
        assert "<b>x</b>" not in lede and "&lt;b&gt;x&lt;/b&gt;" in lede
        assert "<i>y</i>" not in lede

    def test_no_elevation_says_not_adjusted(self, alpine_plan, alpine_forecast):
        bare = dataclasses.replace(alpine_forecast, ele_m=None)
        w = course_weather(alpine_plan, bare, STANDARD_LAPSE_C_PER_KM)
        assert "not adjusted for elevation" in report._weather_lede(w)
        assert "not adjusted for elevation" in report._weather_footer(w)
        assert "--forecast-ele" in report._weather_note(w)
        assert "dotted line" not in report._weather_lede(w)

    def test_no_source_means_no_link(self, alpine_weather):
        forecast = dataclasses.replace(alpine_weather.forecast, source_url=None)
        lede = report._weather_lede(
            dataclasses.replace(alpine_weather, forecast=forecast))
        assert "<a " not in lede

    def test_a_forecast_that_misses_the_race_says_so(
        self, alpine_plan, alpine_forecast
    ):
        gone = dataclasses.replace(alpine_forecast, rows=alpine_forecast.rows[-2:])
        w = course_weather(alpine_plan, gone, STANDARD_LAPSE_C_PER_KM)
        assert "does not reach any hour" in report._weather_lede(w)


@pytest.fixture(scope="module")
def checked_html(alpine_route, alpine_plan, alpine_climbs, alpine_fields, alpine_dark,
                 alpine_weather, alpine_check):
    """The weather report with the paste held against three models."""
    return build_html(alpine_route, alpine_plan, alpine_climbs, alpine_fields,
                      alpine_dark, weather=alpine_weather, crosscheck=alpine_check)


def _reread(check, change):
    """The same check with `change(reading)` applied to every reading."""
    return dataclasses.replace(check, readings=tuple(
        dataclasses.replace(r, **change(r)) for r in check.readings))


def _agreeing(check):
    """The race-day check with every paste moved inside the models' range."""
    return _reread(check, lambda r: {"paste_c": r.low_c})


def _unreached(check, n):
    """The same check with the models missing the last `n` readings."""
    keep, miss = check.readings[:-n], check.readings[-n:]
    return dataclasses.replace(check, readings=keep + tuple(
        dataclasses.replace(r, models=0, low_c=math.nan, high_c=math.nan)
        for r in miss))


class TestCrossCheckInTheReport:
    """The paste held against other models, on the card whose numbers it
    shapes and on the tile that quotes one of them.

    The lesson: the 2026 report put -8 C feels-like in a tile at the top of
    the page, and nothing on the page could say that three independent models
    read 11 to 12 C at the forecast point at that hour."""

    def test_a_disagreement_is_said_once_in_words(self, checked_html):
        assert checked_html.count("<span class=warn>Other models disagree "
                                  "with this forecast.</span>") == 1

    def test_it_leads_the_card_it_casts_doubt_on(self, checked_html):
        assert has(checked_html, "<h2>How cold it will feel</h2><p class=lede>"
                                 "<span class=warn>Other models disagree")

    def test_it_says_against_what_and_how_often(self, checked_html):
        assert has(checked_html,
                   "Held against gfs_seamless, icon_seamless and ecmwf_ifs025 "
                   "at the 11 readings the race reads, it sits outside their "
                   "range at 4 by more than an independent forecast does one "
                   "hour in a hundred: 7.1 &deg;C in daylight, 9.6 &deg;C "
                   "after dark.")

    def test_it_gives_the_worst_reading(self, checked_html):
        assert has(checked_html, "Worst is Fri 13:00 at 1,900 m: 1 &deg;C "
                                 "against their 12 to 13 &deg;C.")

    def test_it_says_what_to_do(self, checked_html):
        assert has(checked_html, "Compare the paste with the live forecast "
                                 "before trusting these numbers. The forecast "
                                 "for Alpine Pass")

    def test_the_coldest_tile_says_which_way_the_models_read(self,
                                                             checked_html):
        assert has(checked_html, "Fri 11:00 &middot; <span class=warn>other "
                                 "models read warmer</span></small>")

    def test_the_tiles_warning_is_not_restyled_as_its_label(self,
                                                             checked_html):
        """The tile's label rule reached every span in the tile, and being
        more specific than `.warn` it painted the warning in the label's grey,
        on a line of its own. Every assertion on the markup passed; a
        screenshot found it. So the label rule reaches the label only."""
        assert has(checked_html, ".tile>span{")
        assert not has(checked_html, ".tile span{")

    def test_the_footer_prints_where_the_models_are(self, checked_html):
        """A file saved for the wrong place is not detected, so its point is
        printed, as the course's and the forecast's are."""
        assert has(checked_html, " Models for 46.200&deg;N, 7.500&deg;E at "
                                 "1,900 m.</footer>")

    def test_an_unchecked_forecast_says_so(self, weather_html):
        assert has(weather_html, "<b>Not checked against other models.</b>")
        assert not has(weather_html, "<span class=warn>other models")
        assert not has(weather_html, " Models for ")

    def test_it_links_what_to_save_and_where(self, weather_html):
        url = models_url(46.2, 7.5, 1900.0, dt.date(2026, 9, 25),
                         dt.date(2026, 9, 26))
        assert has(weather_html, 'Save <a href="{}">'.format(
            url.replace("&", "&amp;")))
        assert has(weather_html, "<code>{}</code>".format(DEFAULT_CROSSCHECK))

    def test_without_weather_there_is_nothing_to_check(self, html):
        assert not has(html, "ther models")


class TestCrossCheckText:
    def test_agreement_says_so_and_what_it_does_not_mean(self, alpine_weather,
                                                         alpine_check):
        lede = report._weather_lede(alpine_weather, _agreeing(alpine_check))
        assert ("Held against gfs_seamless, icon_seamless and ecmwf_ifs025 "
                "at the 11 readings the race reads, it agrees at every one. "
                "That says the paste is no stranger than another model "
                "would be, not that it will be right.") in lede
        assert "class=warn" not in lede and "Not checked" not in lede

    def test_readings_the_models_miss_are_counted(self, alpine_weather,
                                                  alpine_check):
        lede = report._weather_lede(alpine_weather,
                                    _unreached(_agreeing(alpine_check), 2))
        assert ("at 9 of the 11 readings the race reads (the models do not "
                "reach the other 2), it agrees at every one.") in lede

    def test_models_that_miss_the_race_check_nothing(self, alpine_weather,
                                                     alpine_check):
        lede = report._weather_lede(alpine_weather, _unreached(alpine_check, 11),
                                    "https://x.test/?a=1&b=2")
        assert ("<b>Not checked against other models:</b> the models file "
                "does not reach the race.") in lede
        assert 'Save <a href="https://x.test/?a=1&amp;b=2">' in lede

    def test_with_no_address_the_models_go_unmentioned(self, alpine_weather):
        """No address is what a forecast that misses the race is given."""
        assert "other models" not in report._weather_lede(alpine_weather)

    def test_model_names_are_escaped(self, alpine_weather, alpine_check):
        """They are keys from a file someone saved."""
        models = dataclasses.replace(alpine_check.models,
                                     names=("<b>x</b>", "y", "z"))
        lede = report._weather_lede(
            alpine_weather, dataclasses.replace(alpine_check, models=models))
        assert "<b>x</b>" not in lede
        assert "&lt;b&gt;x&lt;/b&gt;, y and z" in lede

    def test_an_unknown_height_is_not_printed(self, alpine_weather, alpine_check):
        lede = report._weather_lede(
            alpine_weather, dataclasses.replace(alpine_check, paste_ele_m=None))
        assert "Worst is Fri 13:00: 1 &deg;C" in lede

    def test_models_that_round_alike_are_one_number(self, alpine_weather,
                                                    alpine_check):
        close = _reread(alpine_check, lambda r: {"low_c": r.high_c - 0.2})
        lede = report._weather_lede(alpine_weather, close)
        assert "against their 13 &deg;C." in lede

    def test_a_paste_above_the_models_has_them_colder(self, alpine_weather,
                                                      alpine_check):
        hot = _reread(alpine_check, lambda r: {"paste_c": r.high_c + 20.0})
        note = report._coldest_note(alpine_weather.coldest, hot)
        assert note.endswith("<span class=warn>other models read colder"
                             "</span>")

    def test_models_either_side_just_disagree(self, alpine_weather, alpine_check):
        """11:00 is read from 11:00 and 13:00; one below and one above."""
        both = _reread(alpine_check, lambda r: (
            {"paste_c": r.high_c + 20.0} if r.time.hour == 13 else {}))
        note = report._coldest_note(alpine_weather.coldest, both)
        assert note.endswith("<span class=warn>other models disagree</span>")

    def test_a_disagreement_elsewhere_leaves_the_tile_alone(self,
                                                            alpine_weather,
                                                            alpine_check):
        """The tile quotes one moment; doubt about another is the card's."""
        late = _reread(_agreeing(alpine_check), lambda r: (
            {"paste_c": r.low_c - 20.0} if r.time.day == 26 else {}))
        assert late.disagreements
        note = report._coldest_note(alpine_weather.coldest, late)
        assert note == "km 12.7 &middot; 2,772 m &middot; Fri 11:00"

    def test_the_address_asks_for_the_height_the_paste_is_read_at(
        self, alpine_route, alpine_plan, alpine_forecast
    ):
        """And the course's own point stands in where the paste has none."""
        bare = dataclasses.replace(alpine_forecast, lat=None, lon=None)
        w = course_weather(alpine_plan, bare, STANDARD_LAPSE_C_PER_KM,
                           forecast_ele=2500.0)
        assert report._models_url(alpine_route, alpine_plan, w) == models_url(
            float(alpine_route.lat[0]), float(alpine_route.lon[0]), 2500.0,
            dt.date(2026, 9, 25), dt.date(2026, 9, 26))

    def test_a_models_file_with_no_point_says_so(self, alpine_check):
        bare = dataclasses.replace(alpine_check.models, lat=None, lon=None,
                                   ele_m=None)
        assert report._check_footer(dataclasses.replace(
            alpine_check, models=bare)) == " Models for their own point."


class TestFuelNotesAfterWeather:
    def test_the_notes_no_longer_say_there_is_no_weather(self, full_html):
        """Once the report can carry a forecast, "no weather" is false. What is
        still missing, and what a fluid or sodium plan would need, is a sweat
        rate and the humidity."""
        assert not has(full_html, "nor any weather")
        assert not has(full_html, "no sweat rate and no weather")
        assert not has(full_html, "a weather forecast and this repo")
        assert has(full_html, "no sweat rate or humidity")
        assert has(full_html, "a sweat rate and the humidity, and neither is here")


class TestTheSodiumCopyMatchesTheModel:
    """The report used to say sodium was not an objective. It is one now, and
    a document that describes a model the code no longer runs is worse than
    one that describes nothing."""

    def test_the_card_no_longer_claims_sodium_is_only_reported(
        self, full_html
    ):
        assert not has(full_html, "Sodium, reported and not solved")
        assert not has(full_html, "it is not an objective")

    def test_the_card_says_what_is_solved_and_what_is_not(self, full_html):
        assert has(full_html, "Sodium, solved within a band")
        assert has(full_html, "Without a sweat rate or humidity")

    def test_the_invariant_list_carries_the_new_rule(self, full_html):
        assert not has(full_html, "Sodium is reported, never solved.")
        assert has(full_html, "Sodium is solved to a band, never to a number.")

    def test_the_off_spike_confession_is_gone(self, full_html):
        assert not has(full_html, "falls outside your spikes")

    def test_the_caffeine_paragraph_no_longer_says_the_solver_ignores_it(
        self, full_html
    ):
        assert not has(full_html, "rather than chosen by the solver")
        assert not has(full_html, "cannot move a single unit of anything else")

    def test_the_footer_states_the_band_it_solved_against(self, full_html):
        """The footer is the list of numbers the report used rather than the
        ones it was handed -- the coordinates are there for the same reason.
        The band is now one of them."""
        assert has(full_html, "Sodium solved to a 300 to 800 mg/h band")

    def test_a_report_with_no_shelf_claims_no_band(self, html):
        """The clause is guarded because a run with no product CSV solved
        nothing, and a footer is the last place to state a number that was
        never used."""
        assert not has(html, "Sodium solved to a")




class TestTheRetuneCardNamesTheLegs:
    def test_it_counts_the_per_leg_positions(self, alpine_fuel, alpine_grid,
                                            alpine_gear):
        card = report._retune_card(alpine_fuel, alpine_grid, alpine_gear)
        assert "All 780 combinations" in card

    def test_the_method_counts_positions_per_leg(self, full_html):
        assert has(full_html, "per-leg options were solved by the same code")

    def test_it_says_a_leg_can_be_set_on_its_own(self, full_html):
        assert has(full_html, "You can also set any single leg")
        assert has(full_html, "Sets every leg you have not set by hand.")

    def test_there_is_one_button_to_undo_every_leg(self, full_html):
        assert has(full_html, "id=reset-all")

    def test_the_full_report_carries_the_live_table(self, full_html):
        assert has(full_html, "<table id=fuel-table class=live>")

class TestTheFuelTableColumns:
    def test_thirteen_columns_live_or_not(self, alpine_fuel):
        """The controls live inside cells; they never add a column. A printed
        report and a live one line up."""
        for live in (False, True):
            table = report._fuel_table_html(alpine_fuel, live=live)
            head = table.split("</thead>")[0]
            assert head.count("</th>") == 13, live

    def test_the_dial_columns_are_named(self, alpine_fuel):
        table = report._fuel_table_html(alpine_fuel)
        assert "<th class=n>Credit</th>" in table
        assert "<th class=n>Drink mix</th>" in table

    def test_a_credit_names_the_station_it_is_eaten_at(self, alpine_fuel):
        """Rows are named by the station a leg ends at, and a credit is eaten
        at the one it starts at. Without the name, 80 g on leg 3 is a puzzle
        about which table the pasta is on."""
        table = report._fuel_table_html(alpine_fuel)
        with_station = [lf for lf in alpine_fuel.legs
                        if lf.leg.start_station is not None]
        assert table.count("<small class=at>") == len(with_station) == 7
        for lf in with_station:
            assert "at {}</small>".format(lf.leg.start_name) in table

    def test_the_static_table_has_no_controls(self, alpine_fuel):
        table = report._fuel_table_html(alpine_fuel)
        assert "class=step" not in table
        assert "fuel-sub-" not in table
        assert " class=live" not in table


class TestTheLiveFuelTable:
    def test_it_is_marked_live(self, alpine_fuel):
        assert "<table id=fuel-table class=live>" in report._fuel_table_html(
            alpine_fuel, live=True)

    def test_every_control_is_there(self, alpine_fuel, alpine_products):
        """A credit stepper on every leg that starts at a station, a sachet
        stepper on every leg, and a nudge per product per leg -- each dial
        twice, once in its column and once in the folded row for a phone."""
        table = report._fuel_table_html(alpine_fuel, live=True)
        legs = len(alpine_fuel.legs)
        credited = sum(lf.leg.start_station is not None
                       for lf in alpine_fuel.legs)
        nudged = sum(not p.is_drink_mix for p in alpine_products)
        assert table.count("<span class=step ") == \
            2 * credited + 2 * legs + legs * nudged == 70
        assert table.count("<span class=fold>") == credited + legs

    def test_every_leg_has_a_folded_row_and_an_edit_button(self, alpine_fuel):
        table = report._fuel_table_html(alpine_fuel, live=True)
        for lf in alpine_fuel.legs:
            assert "id=fuel-sub-{} hidden>".format(lf.leg.index) in table
            assert "aria-controls=fuel-sub-{}>edit".format(
                lf.leg.index) in table

    def test_at_rest_every_reset_is_hidden(self, alpine_fuel):
        """Reset is offered only where there is something to reset."""
        table = report._fuel_table_html(alpine_fuel, live=True)
        assert table.count("class=reset hidden>") == len(alpine_fuel.legs)
        assert "class=reset>" not in table

    def test_drink_mix_has_no_nudge(self, alpine_fuel, alpine_products):
        """It has its own column. Two controls for one count would disagree
        the first time both were used."""
        k = [p.is_drink_mix for p in alpine_products].index(True)
        table = report._fuel_table_html(alpine_fuel, live=True)
        assert "data-act=nudge" in table
        for lf in alpine_fuel.legs:
            assert "data-act=nudge data-leg={} data-k={}>".format(
                lf.leg.index, k) not in table

    def test_every_button_says_what_it_moves(self, alpine_fuel):
        table = report._fuel_table_html(alpine_fuel, live=True)
        assert 'aria-label="Leg 3 station credit, up"' in table
        assert 'aria-label="Leg 2 drink mix, down"' in table
        assert 'aria-label="Leg 5 Energy Bar, up"' in table


class TestAHandSetLeg:
    """Leg 3 given its own credit, and leg 3 given one gel fewer. The marker is
    words: colour follows the entity, and a leg set by hand is the same leg."""

    @pytest.fixture(scope="class")
    @classmethod
    def credited(cls, alpine_legs, alpine_carry_legs, alpine_products, alpine_dark):
        from legwork_ultra.nutrition import LegOverride, build_fuel_plan

        return build_fuel_plan(
            alpine_legs, alpine_products, carry_legs=alpine_carry_legs,
            dark=alpine_dark, overrides={3: LegOverride(station_carbs_g=80.0)})

    @pytest.fixture(scope="class")
    @classmethod
    def nudged(cls, alpine_legs, alpine_carry_legs, alpine_products, alpine_dark):
        from legwork_ultra.nutrition import LegOverride, build_fuel_plan

        gel = tuple(-1 if p.name == "Energy Gel" else 0
                    for p in alpine_products)
        return build_fuel_plan(
            alpine_legs, alpine_products, carry_legs=alpine_carry_legs,
            dark=alpine_dark, overrides={3: LegOverride(nudges=gel)})

    def test_a_pinned_leg_says_so(self, credited):
        table = report._fuel_table_html(credited, live=True)
        assert table.count("set by hand") == 1
        assert table.count("class=reset>") == 1

    def test_its_credit_is_the_one_it_was_given(self, credited):
        """The dial's position, not the master's."""
        table = report._fuel_table_html(credited)
        assert "80 g<small class=at>" in table

    def test_the_printed_table_says_so_too(self, credited):
        """A report opened without the script is still the plan the runner
        set, and should say which parts they set."""
        assert "set by hand" in report._fuel_table_html(credited)

    def test_a_nudge_is_named_and_is_not_a_pin(self, nudged):
        """A nudge moves a count; it does not take the leg off the master
        dials. Its words say what moved, and the reset is offered."""
        table = report._fuel_table_html(nudged, live=True)
        assert "1 fewer Energy Gel" in table
        assert "set by hand" not in table
        assert table.count("class=reset>") == 1


class TestTheRetuneScriptSetsLegs:
    def test_a_press_goes_through_the_model(self):
        """The page moves its state through `stepState` and reads it back
        through the same functions Node runs in test_jsmodel."""
        for needle in ("stepState(", "STATE.over", "STATE.nudge",
                       "checkpointText(RETUNE,STATE"):
            assert needle in report._JS, needle

    def test_it_still_paints_through_one_call_site(self):
        """Asserted on `_JS`, where the count means something: plotly.js is
        not in it."""
        assert report._JS.count("Plotly.react") == 1

    def test_the_model_is_part_of_the_script(self):
        assert report._JS_MODEL in report._JS

    def test_the_per_leg_rows_are_the_ones_python_reads(self):
        for row in ("'station_carbs_g.'", "'drink_mix_per_leg.'", "'nudge.'"):
            assert row in report._JS, row


class TestTheLiveTableIsStyled:
    def test_markers_and_stations_are_small_words(self):
        assert ".mark,.at,.size{" in report._CSS

    def test_a_phone_folds_the_dial_columns_into_the_edit_row(self):
        """Thirteen columns do not fit at 375 px. The two dial columns go and
        their steppers appear in the row that edit opens."""
        assert "@media (max-width:760px)" in report._CSS
        assert "#fuel-table.live .nudges>.fold{display:inline-flex}" in \
            report._CSS
