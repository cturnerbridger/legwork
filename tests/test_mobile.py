"""Tests for in-race mobile cue cards module."""
import datetime as dt
import html as htmllib
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from legwork_ultra.route import Route
from legwork_ultra.aidstations import load_stations, derive_legs
from legwork_ultra.pacing import build_plan
from legwork_ultra.cli import find_gpx
from legwork_ultra.solar import dark_fraction
from legwork_ultra.mobile import (
    slice_leg_pieces,
    LegPiece,
    generate_leg_svg,
    generate_course_defs,
    generate_course_strip,
    build_mobile_deck,
    MobileDeck,
    MobileCard,
    render_mobile_html,
)


@pytest.fixture(scope="session")
def course_data(alpine_route, alpine_plan, alpine_legs):
    return alpine_route, alpine_plan, alpine_legs


@pytest.fixture(scope="module")
def full_deck(alpine_route, alpine_plan, alpine_legs, alpine_fuel, alpine_weather, alpine_dark,
              alpine_check):
    """The deck exactly as the CLI builds it: fuel, weather, darkness, and
    the weather held against other models."""
    return build_mobile_deck(
        alpine_route, alpine_plan, alpine_legs,
        fuel_plan=alpine_fuel, conditions=alpine_weather, dark=alpine_dark,
        title="Alpine 100",
        crosscheck=alpine_check,
    )


@pytest.fixture(scope="module")
def full_html(full_deck):
    return render_mobile_html(full_deck)


def _words(html_out):
    """The page with its non-breaking spaces read as spaces. The page binds
    each number to its unit; the card's words are what the tests compare."""
    return html_out.replace("\u00a0", " ")


def _article(html_out, i):
    """The markup of the i-th card (0-based)."""
    return _words(html_out).split('<article class="mobile-card"')[i + 1].split("</article>")[0]


def _css_rules(html_out):
    css = re.search(r"<style>(.*?)</style>", html_out, re.S).group(1)
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    rules = []
    for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        decls = {}
        for d in body.split(";"):
            if ":" in d:
                k, v = d.split(":", 1)
                decls.setdefault(k.strip(), []).append(v.strip())
        rules.append((sel.strip(), decls))
    return rules


def _luminance(hex_):
    h = hex_.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    rgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast(a, b):
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _signed(x):
    """How the deck prints a whole number: a real minus sign, never -0."""
    n = round(x)
    return f"−{-n}" if n < 0 else f"{n}"


def test_a_piece_carries_no_fuel_line_because_it_repeated_the_leg(full_deck, full_html):
    """Every hour of a leg printed the same 'Target ~53g carbs & fluid': the
    leg's rate, nine times, saying nothing the leg had not already said. Fuel
    lives once per leg, in the block you read at the station."""
    for card in full_deck.cards:
        for p in card.pieces:
            assert not hasattr(p, "fuel_cue")
    assert "Target ~" not in full_html


def test_generate_leg_svg_returns_valid_vector_path(course_data):
    """SVG profile must contain valid <svg> and <path> tags with correct bounds."""
    route, plan, legs = course_data
    svg = generate_leg_svg(legs[0], route, slice_leg_pieces(legs[0], plan, route))
    assert svg.startswith("<svg")
    assert "</svg>" in svg
    assert 'viewBox="0 0 320 124"' in svg
    assert 'd="M' in svg
    assert "fill=" in svg


def test_generate_leg_svg_short_slice(course_data):
    """A leg of one point has no profile to draw, and draws none."""
    route, plan, legs = course_data
    mock_leg = replace(legs[0], start_i=0, end_i=0)
    svg = generate_leg_svg(mock_leg, route)
    assert svg.startswith('<svg viewBox="0 0 320 124"')
    assert "<path" not in svg


def test_the_profile_puts_the_high_point_where_it_is_on_the_ground(alpine_route, alpine_plan, alpine_legs):
    """The profile sampled forty points by index, so the peak sat wherever the
    GPS happened to log most densely, and could miss the summit altogether. It
    is drawn against distance now, with the true high point kept."""
    for leg in alpine_legs:
        d0, d1 = alpine_route.dist[leg.start_i], alpine_route.dist[leg.end_i]
        k = leg.start_i + int(np.argmax(alpine_route.ele[leg.start_i:leg.end_i + 1]))
        want = (alpine_route.dist[k] - d0) / (d1 - d0) * 320
        svg = generate_leg_svg(leg, alpine_route)
        cx = float(re.search(r'class="pk" cx="([\d.]+)"', svg).group(1))
        assert abs(cx - want) <= 1.0, f"leg {leg.index}: peak at {cx}, ground says {want:.1f}"


def test_the_profile_labels_its_start_high_and_end(alpine_route, alpine_plan, alpine_legs):
    """Three unlabelled dots told you the shape and not the numbers, and the
    numbers are what you compare with your watch's altimeter."""
    leg = alpine_legs[0]
    ele = alpine_route.ele[leg.start_i:leg.end_i + 1]
    svg = generate_leg_svg(leg, alpine_route)
    for metres in (ele[0], ele.max(), ele[-1]):
        assert f">{round(float(metres)):,} m<" in svg


def test_build_mobile_deck_creates_all_cards(course_data):
    """Mobile deck must generate exactly one card per leg with correct fields."""
    route, plan, legs = course_data
    deck = build_mobile_deck(route, plan, legs)
    assert isinstance(deck, MobileDeck)
    assert len(deck.cards) == len(legs)
    assert deck.total_distance_km > 0
    assert deck.total_ascent_m > 0
    assert deck.target_hours == plan.target_hours
    card1 = deck.cards[0]
    assert isinstance(card1, MobileCard)
    assert card1.leg_index == 1
    assert card1.total_legs == len(legs)
    assert card1.start_name == "START"
    assert card1.end_name == "Pass Creek"
    assert card1.distance_km > 0
    assert len(card1.pieces) > 0
    assert all(isinstance(p, LegPiece) for p in card1.pieces)
    assert "h " in card1.duration_str
    assert card1.min_ele_m <= card1.max_ele_m
    assert card1.svg_profile.startswith("<svg")


def test_build_mobile_deck_with_fuel_and_weather(full_deck):
    """Mobile deck populates nutrition items and weather when provided."""
    card1 = full_deck.cards[0]
    assert card1.target_carbs_g > 0
    assert card1.carbs_per_hour > 0
    assert len(card1.carried_items) > 0
    assert isinstance(card1.carried_items[0], tuple)
    assert isinstance(card1.carried_items[0][0], int)
    assert isinstance(card1.carried_items[0][1], str)
    assert all(c.weather_line and "°C" in c.weather_line for c in full_deck.cards)
    assert any(
        name == "Isotonic Drink Mix" for c in full_deck.cards for _, name in c.eat_items
    )


def test_the_cutoff_is_the_stations_own_clock_or_nothing(course_data):
    """A gate is a fact of the race, so it is printed as the station's own
    time, whatever the plan happens to say. A station without one says
    nothing rather than inventing a line."""
    route, plan, legs = course_data
    leg = legs[0]
    station = leg.end_station

    gate = dt.datetime(2026, 9, 25, 15, 13)
    gated = replace(leg, end_station=replace(station, gate=gate))
    deck = build_mobile_deck(route, plan, [gated])
    assert deck.cards[0].gate_str == "15:13"
    assert deck.cards[0].cutoff_line == "Cutoff 15:13"

    ungated = replace(leg, end_station=replace(station, gate=None))
    bare = build_mobile_deck(route, plan, [ungated])
    assert bare.cards[0].gate_str is None
    assert bare.cards[0].cutoff_line is None


def test_the_full_deck_is_under_100kb(full_html):
    """The size budget is for the deck the CLI writes -- fuel, weather,
    darkness and the models' check included -- not for the bare one, which
    is the smallest it gets."""
    size_bytes = len(full_html.encode("utf-8"))
    assert size_bytes < 100_000, f"Mobile HTML is too large: {size_bytes} bytes"
    assert "<!DOCTYPE html>" in full_html
    assert "data:application/manifest+json" in full_html
    assert "navigator.serviceWorker" in full_html
    assert "touchmove" in full_html
    assert "Pass Creek" in full_html


def test_render_mobile_html_has_no_external_resources(full_html):
    """Mobile HTML must not fetch any remote stylesheet, script, or font."""
    assert '<link rel="stylesheet"' not in full_html
    assert "<script src=" not in full_html
    assert "http://" not in full_html.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert "https://" not in full_html


def test_render_mobile_html_full_features(full_html):
    """Rendered HTML must include controls, light mode styling, cards and hours."""
    assert "#ffffff" in full_html
    assert 'id="prev-btn"' in full_html
    assert 'id="next-btn"' in full_html
    assert 'class="leg-bar"' in full_html
    assert "touchstart" in full_html
    assert "touchend" in full_html
    assert "ArrowLeft" in full_html
    assert "ArrowRight" in full_html
    assert "localStorage" in full_html
    assert "wakeLock" in full_html
    assert "Coldest" in full_html


# --- the hero -------------------------------------------------------------


def test_the_leg_distance_is_printed_once(full_deck, full_html):
    """The hero prints the leg distance once, not repeated across metric tiles."""
    hero = _article(full_html, 0).split('<div class="steep">')[0]
    dist_text = f"{full_deck.cards[0].distance_km:.1f} km"
    assert hero.count(dist_text) == 1


def test_the_cutoff_is_not_coloured_by_how_close_it_is(course_data):
    """Colour follows the entity, never its value: the buffer was green when
    positive and red when negative."""
    route, plan, legs = course_data
    leg = legs[0]
    classes = []
    for delta in (dt.timedelta(hours=2), -dt.timedelta(minutes=20)):
        gated = replace(
            leg, end_station=replace(leg.end_station, gate=leg.end_clock + delta)
        )
        out = render_mobile_html(build_mobile_deck(route, plan, [gated]))
        classes.append(re.search(r'<div class="(cutoff[^"]*)"', out).group(1))
        assert "green" not in out and ' red"' not in out
    assert classes[0] == classes[1]


# --- before you go --------------------------------------------------------


def test_the_food_block_says_eat_on_this_leg_not_leave_station_with(full_html):
    """There are no drop bags: everything eaten on leg 6 was on your back at
    the start line. 'Leave Station With' implied a resupply that never comes."""
    assert "Leave Station With" not in full_html
    assert "Eat and drink on this leg" in full_html


def test_the_drink_line_gives_the_leg_volume(full_deck, alpine_fuel):
    """How much the leg drinks, which is what decides whether the mix is
    right. The sachets themselves are counted in the eat list, beside
    everything else that comes out of the pack."""
    counts = {lf.mix_units for lf in alpine_fuel.legs}
    assert {0, 1, 2} <= counts
    for card, lf in zip(full_deck.cards, alpine_fuel.legs):
        ml = f"Drink ~{round(lf.fluid_ml, -1):,.0f} ml this leg"
        if lf.mix_units == 0:
            assert card.drink_str == ml + " · plain water"
        else:
            assert card.drink_str == ml


def test_only_a_leg_whose_sachets_want_more_water_than_it_drinks_says_strong(
    alpine_route, alpine_plan, alpine_legs, alpine_products, alpine_dark, full_deck, alpine_fuel
):
    """Only legs whose drink-mix water demand exceeds planned intake are flagged."""
    from legwork_ultra.nutrition import FuelTargets, build_fuel_plan

    flagged = [c.leg_index for c in full_deck.cards if c.mix_note]
    assert flagged == [lf.leg.index for lf in alpine_fuel.legs if lf.concentration_flag]

    # At 300 ml/h, legs carrying 2 sachets (1,000 ml) drink < 1,000 ml and must flag.
    low_fluid = build_fuel_plan(
        alpine_legs, alpine_products,
        FuelTargets(fluid_ml_per_hour=300.0), dark=alpine_dark,
    )
    tight_deck = build_mobile_deck(
        alpine_route, alpine_plan, alpine_legs, fuel_plan=low_fluid, dark=alpine_dark,
    )
    strong_cards = [c for c in tight_deck.cards if c.mix_note]
    assert [c.leg_index for c in strong_cards] == [
        lf.leg.index for lf in low_fluid.legs if lf.concentration_flag
    ]
    assert strong_cards and "so the mix will be strong" in strong_cards[0].mix_note


def test_sodium_outside_the_guide_is_said_in_words(full_deck, full_html, alpine_fuel):
    band = alpine_fuel.targets.sodium_band
    for card, lf in zip(full_deck.cards, alpine_fuel.legs):
        flag = lf.sodium_flag(band)
        if not flag:
            assert card.sodium_note is None
            continue
        side = "above" if flag == "high" else "below"
        assert card.sodium_note == (
            f"Sodium {lf.sodium_mg_per_hour:.0f} mg/h is {side} the "
            f"{band[0]:.0f}–{band[1]:.0f} guide"
        )
    # Since an electrolyte joined the shelf no leg of the real plan sits
    # outside the band, so the words must be absent from every card.
    for i, card in enumerate(full_deck.cards):
        if card.sodium_note is None:
            assert "guide" not in _article(full_html, i)
        else:
            assert card.sodium_note in _article(full_html, i)


def test_the_eating_cadence_counts_only_what_you_chew(full_deck, alpine_fuel):
    """A clock to eat by is easier to follow than a count. Sachets are drunk
    and a caffeine tablet carries no carbohydrate, so neither sets the pace."""
    for card, lf in zip(full_deck.cards, alpine_fuel.legs):
        eaten = sum(n for p, n in lf.items if p.carbs_g > 0 and not p.is_drink_mix)
        if eaten < 2:
            assert card.eat_every_min is None
        else:
            want = max(5, int(round(lf.leg.hours * 60 / eaten / 5)) * 5)
            assert card.eat_every_min == want
    assert full_deck.cards[0].eat_every_min == 45
    assert "one every ~45 min" in _words(render_mobile_html(full_deck))


def test_the_eat_list_counts_the_sachets_with_the_food(full_deck, full_html, alpine_fuel):
    """On the drink line the sachets were easy to miss; they are carbohydrate
    out of the pack like a gel, so they are listed with the rest. A leg whose
    only fuel is a sachet still gets its eat block and its carbs line."""
    card = full_deck.cards[0]
    assert (2, "Isotonic Drink Mix") in card.eat_items
    assert (2, "Energy Bar") in card.eat_items
    for i, (card, lf) in enumerate(zip(full_deck.cards, alpine_fuel.legs)):
        mixes = [(n, p.name) for p, n in lf.items if n > 0 and p.is_drink_mix]
        assert [item for item in card.eat_items if item in mixes] == mixes
        page = _article(full_html, i)
        for n, name in mixes:
            assert f"<li><b>{n}</b> {name}</li>" in page
        if card.eat_items:
            assert f"{card.target_carbs_g:.0f} g carbs" in page


def test_the_caffeine_swallow_is_in_the_block_you_read_at_the_station(
    full_deck, full_html, alpine_fuel
):
    """The hour row is where you are when it is due; the station block is
    where you decide which pocket the tablets go in."""
    placed = [s for s in alpine_fuel.spikes if s.units > 0]
    for spike in placed:
        cards = [
            c for c in full_deck.cards
            if c.start_clock <= spike.swallow < c.end_clock
        ]
        assert len(cards) == 1
        assert cards[0].caffeine_cues == [
            f"Swallow {spike.mg:.0f} mg caffeine at {spike.swallow:%H:%M}, for {spike.name}"
        ]
    assert full_html.count('class="go-caf"') == len(placed)


# --- light and weather ----------------------------------------------------


def test_the_leg_that_runs_into_dusk_says_when_it_gets_dark(full_deck, alpine_dark):
    """Head-torch time was nowhere on the phone: the CLI passed no darkness at
    all. The leg that crosses dusk says the clock time; legs wholly in the
    dark say so; legs in daylight say nothing."""
    dusk = alpine_dark[0][0]
    for card in full_deck.cards:
        f = dark_fraction(card.start_clock, card.end_clock, alpine_dark)
        if card.start_clock < dusk < card.end_clock:
            assert card.light_cue == f"Dark from {dusk:%H:%M}"
        elif f >= 1.0 - 1e-9:
            assert card.light_cue == "Dark all leg"
        else:
            assert card.light_cue is None
    assert [c.leg_index for c in full_deck.cards if c.light_cue == f"Dark from {dusk:%H:%M}"] == [4]


def test_a_leg_that_runs_into_dawn_says_until_when(alpine_route, alpine_plan, alpine_legs):
    leg = alpine_legs[0]
    night = [(leg.start_clock - dt.timedelta(hours=1), leg.start_clock + dt.timedelta(hours=2))]
    card = build_mobile_deck(alpine_route, alpine_plan, [leg], dark=night).cards[0]
    assert card.light_cue == "Dark until 10:00"


def test_darkness_that_ends_at_the_finish_is_not_a_dawn(full_deck, alpine_plan, alpine_dark):
    """The intervals are clipped to the race window, so the last one ends at the
    finish line, not at sunrise. Leg 9 must not promise daylight at 06:00."""
    assert alpine_dark[-1][1] == alpine_plan.finish_time
    assert full_deck.cards[-1].light_cue == "Dark all leg"


def test_the_weather_names_the_legs_own_coldest_point(full_deck, alpine_weather):
    """Each card names the leg's own coldest point and feels-like temperature."""
    line = full_deck.cards[0].weather_line
    assert line.startswith("Coldest ")
    assert "feels " in line
    for card in full_deck.cards:
        mask = (
            (alpine_weather.km >= card.start_km) & (alpine_weather.km <= card.end_km)
            & np.isfinite(alpine_weather.feels_c)
        )
        k = np.flatnonzero(mask)[int(np.argmin(alpine_weather.feels_c[mask]))]
        assert card.weather_line.startswith(f"Coldest {round(float(alpine_weather.ele[k])):,} m")


def test_a_feels_like_just_below_freezing_reads_zero_not_minus_zero(
    alpine_route, alpine_plan, alpine_legs, alpine_weather
):
    """-0.4 degrees formats as '-0' under a plain :.0f, which on a card read in
    the cold looks like a typo for something colder. It is zero."""
    chilled = replace(
        alpine_weather,
        air_c=np.full_like(alpine_weather.air_c, -0.2),
        feels_c=np.full_like(alpine_weather.feels_c, -0.4),
    )
    deck = build_mobile_deck(alpine_route, alpine_plan, alpine_legs, conditions=chilled)
    for card in deck.cards:
        assert " 0 °C" in card.weather_line
        assert "−0" not in card.weather_line and "-0" not in card.weather_line
        assert card.weather_note is None


def test_feels_below_freezing_is_said_in_words(full_deck):
    """Colour follows the entity, so a cold number is flagged in words. The
    last temperature on the line is the feels-like, or the air when the two
    round alike and feels is not printed separately."""
    for card in full_deck.cards:
        feels = re.findall(r"(−?\d+) °C", card.weather_line)[-1]
        cold = feels.startswith("−")
        assert (card.weather_note == "Feels below freezing") == cold
    assert full_deck.cards[0].weather_note == "Feels below freezing"


def test_an_unadjusted_forecast_says_so(alpine_route, alpine_plan, alpine_legs, alpine_weather):
    flat = replace(alpine_weather, adjusted=False)
    card = build_mobile_deck(alpine_route, alpine_plan, alpine_legs[:1], conditions=flat).cards[0]
    assert card.weather_line.endswith("not height-adjusted")


def _flipped(check, *hours):
    """The check with the paste put above every model at the readings that
    disagree, or only at those on `hours` when any are named."""
    return replace(check, readings=tuple(
        replace(r, paste_c=r.high_c + 2 * r.tolerance_c)
        if r.disagrees and (not hours or r.time.hour in hours) else r
        for r in check.readings))


def test_the_legs_that_read_a_disagreeing_forecast_say_so_in_words(full_deck, full_html):
    """Daylight legs reading the cold midday readings carry the disagreement flag."""
    notes = [c.check_note for c in full_deck.cards]
    assert notes == ["Other models read warmer"] * 3 + [None] * 5
    cond = _article(full_html, 0).split('<h2 class="sec">Conditions</h2>')[1]
    assert '<div class="flag">Other models read warmer</div>' in cond
    assert "Other models" not in _article(full_html, 3)


def test_without_the_models_no_card_is_doubted(alpine_route, alpine_plan, alpine_legs, alpine_weather):
    deck = build_mobile_deck(alpine_route, alpine_plan, alpine_legs, conditions=alpine_weather)
    assert all(c.check_note is None for c in deck.cards)
    assert "Other models" not in render_mobile_html(deck)


def test_models_that_read_colder_say_colder(alpine_route, alpine_plan, alpine_legs, alpine_weather,
                                            alpine_check):
    deck = build_mobile_deck(alpine_route, alpine_plan, alpine_legs[:3], conditions=alpine_weather,
                             crosscheck=_flipped(alpine_check))
    assert [c.check_note for c in deck.cards] == ["Other models read colder"] * 3


def test_each_leg_is_doubted_by_its_own_readings_alone(alpine_route, alpine_plan, alpine_legs,
                                                       alpine_weather, alpine_check):
    """Leg 1 ends at 12:43, before the plan reads anything of 15:00. Putting
    that one reading the other side of the models leaves leg 1 warmer, and
    the two legs that do read it disagree both ways at once."""
    deck = build_mobile_deck(alpine_route, alpine_plan, alpine_legs[:3], conditions=alpine_weather,
                             crosscheck=_flipped(alpine_check, 15))
    assert [c.check_note for c in deck.cards] == [
        "Other models read warmer", "Other models disagree", "Other models disagree"]


# --- piece by piece -------------------------------------------------------


def test_a_climb_or_descent_carries_its_gradient_and_rolling_does_not(full_deck):
    """'Climb' does not tell you whether to run or hike; the grade does. A
    rolling stretch has no useful net grade, so it prints none."""
    seen = 0
    for card in full_deck.cards:
        for p in card.pieces:
            if p.kind == "Rolling":
                assert p.grade_pct is None
            else:
                seen += 1
                want = (p.ascent_m - p.descent_m) / (p.distance_km * 1000) * 100
                assert p.grade_pct == pytest.approx(want)
    assert seen > 0


def test_a_spike_with_no_tablet_on_the_shelf_gives_no_caffeine_cue(
    alpine_route, alpine_plan, alpine_legs, alpine_fuel
):
    """A spike whose units are zero was asked for and never placed, because the
    shelf carries no tablet. Telling the runner to swallow what they are not
    carrying is worse than saying nothing."""
    empty = replace(
        alpine_fuel,
        spikes=tuple(replace(s, units=0, mg=0.0) for s in alpine_fuel.spikes),
    )
    deck = build_mobile_deck(alpine_route, alpine_plan, alpine_legs, fuel_plan=empty)
    assert not any(card.caffeine_cues for card in deck.cards)


def test_a_piece_with_no_downhill_renders_zero_not_minus_zero(course_data):
    """A piece of pure climbing sums its downhill steps to -0.0, and the row
    then printed '↓-0 m'. Leg 6's first piece does it on this course."""
    route, plan, legs = course_data
    deck = build_mobile_deck(route, plan, legs[:1])
    card = deck.cards[0]
    first = replace(card.pieces[0], ascent_m=412.0, descent_m=-0.0)
    card = replace(card, descent_m=-0.0, pieces=[first])
    html_out = _words(render_mobile_html(replace(deck, cards=[card])))
    assert "↑412 m" in html_out and "↓0 m" in html_out
    assert "↓-0" not in html_out and "↓−0" not in html_out


# --- legibility and touch -------------------------------------------------


def test_the_type_uses_four_sizes_and_none_below_13px(full_html):
    """Eleven sizes from 10 to 22 px made every line compete, and 10 px is
    unreadable at arm's length on a moving phone."""
    sizes = set()
    for _, decls in _css_rules(full_html):
        for v in decls.get("font-size", []):
            sizes.add(v)
    assert sizes == {"13px", "15px", "20px", "32px"}
    body = full_html.split("</style>", 1)[1]
    assert "font-size" not in body


def test_every_text_colour_holds_seven_to_one_against_its_background(full_html):
    """Grey labels at #94a3b8 are 2.6:1 on white; in alpine sun they vanish.
    AAA contrast is the floor for anything read outdoors."""
    checked = 0
    for sel, decls in _css_rules(full_html):
        props = ["color"] + (["fill"] if sel.endswith("text") else [])
        for prop in props:
            for v in decls.get(prop, []):
                if not v.startswith("#"):
                    continue
                bg = next(
                    (b for b in decls.get("background", []) + decls.get("background-color", [])
                     if b.startswith("#")),
                    "#ffffff",
                )
                assert _contrast(v, bg) >= 7.0, f"{sel} {prop} {v} on {bg}"
                checked += 1
    assert checked >= 10


def test_every_control_is_a_gloved_thumb_wide(full_html):
    """The prev and next buttons were 29 px tall and the leg pills 34 px."""
    rules = {sel: decls for sel, decls in _css_rules(full_html)}

    def px(decls, *props):
        return max(
            float(v[:-2]) for p in props for v in decls.get(p, []) if v.endswith("px")
        )

    for sel in (".nav-btn", ".wake-btn", ".leg-seg"):
        assert px(rules[sel], "height", "min-height") >= 48, sel
    assert px(rules[".nav-btn"], "width", "min-width") >= 48


def test_the_leg_bar_has_one_segment_per_leg(full_deck, full_html):
    assert full_html.count('class="leg-seg"') == len(full_deck.cards)
    assert "jump-pill" not in full_html


def test_the_deck_draws_icons_not_emoji(full_html):
    """Emoji render differently on every phone, and some not at all."""
    text = htmllib.unescape(full_html)
    bad = [
        c for c in text
        if 0x1F300 <= ord(c) <= 0x1FAFF or 0x2600 <= ord(c) <= 0x27BF or ord(c) == 0xFE0F
    ]
    assert not bad, bad[:5]
    assert not re.search(r"\\u2[67][0-9a-fA-F]{2}", full_html)
    assert '<symbol id="i-drop"' in full_html


def test_the_wake_button_says_what_it_does(full_html):
    """'Screen' did not say whether the screen was being kept on."""
    assert "Keep awake" in full_html
    assert "Screen" not in full_html


def test_the_card_viewport_cannot_be_scrolled_sideways(full_html):
    """scrollIntoView on the active pill scrolled the hidden-overflow viewport
    1,099 px sideways, so the transform and the visible card disagreed."""
    rules = {sel: decls for sel, decls in _css_rules(full_html)}
    assert "clip" in rules[".card-viewport"]["overflow"]
    assert "scrollIntoView" not in full_html
    assert "scrollLeft = 0" in full_html


def test_the_card_viewport_is_held_to_the_screen_so_the_leg_bar_stays_on_it(full_html):
    """A flex child's minimum height is its content by default. Without
    min-height:0 the viewport grew to leg 1's full 1,283 px, the card had
    nothing to scroll, and the leg bar sat 530 px below a 812 px screen."""
    rules = {sel: decls for sel, decls in _css_rules(full_html)}
    assert rules[".card-viewport"].get("min-height") == ["0"]


def test_no_number_wraps_away_from_its_unit(full_html):
    """At 375 px leg 1's weather line ended on 'feels −8' and began the next
    line with '°C'. The card's words keep plain spaces; the page binds them."""
    page = full_html.split("</style>", 1)[1].split("<script>", 1)[0]
    page = re.sub(r"<svg.*?</svg>", "", page, flags=re.S)
    loose = re.findall(r"\d (?:°C|km/h|km|ml|mg/h|g/h|g|m|min)\b", page)
    assert not loose, loose[:5]
    assert "\u00a0°C" in page


# --- the leg's own pieces --------------------------------------------------


def test_the_pieces_cover_the_leg_and_sum_to_its_vertical(course_data):
    """The pieces partition the leg: no gap, no overlap, and between them the
    same distance and vertical as the leg they describe."""
    route, plan, legs = course_data
    for leg in legs:
        pieces = slice_leg_pieces(leg, plan, route)
        assert [p.index for p in pieces] == list(range(1, len(pieces) + 1))
        assert pieces[0].start_km == pytest.approx(leg.start_km, abs=0.02)
        assert pieces[-1].end_km == pytest.approx(leg.end_km, abs=0.02)
        for a, b in zip(pieces, pieces[1:]):
            assert b.start_km == pytest.approx(a.end_km, abs=1e-9)
        assert sum(p.ascent_m for p in pieces) == pytest.approx(leg.ascent, abs=1.5)
        assert sum(p.descent_m for p in pieces) == pytest.approx(leg.descent, abs=1.5)
        assert sum(p.distance_km for p in pieces) == pytest.approx(leg.distance_km, abs=0.02)


def test_leg_one_is_its_climbs_and_descents_not_its_hours(course_data):
    """Pieces follow real climbs and descents rather than arbitrary clock hours."""
    route, plan, legs = course_data
    pieces = slice_leg_pieces(legs[0], plan, route)
    assert [p.kind for p in pieces] == ["Climb"]
    first = pieces[0]
    assert first.distance_km == pytest.approx(12.0, abs=0.2)
    assert first.start_ele_m == pytest.approx(1102, abs=15)
    assert first.end_ele_m == pytest.approx(2728, abs=25)
    assert first.grade_pct == pytest.approx(13.5, abs=0.5)
    assert first.minutes == pytest.approx(175, abs=5)


def test_a_stub_left_where_the_station_cuts_a_climb_is_not_its_own_row(course_data):
    """A small stub at a leg boundary folds into the piece beside it."""
    route, plan, legs = course_data
    for leg in legs:
        pieces = slice_leg_pieces(leg, plan, route)
        assert pieces[0].start_km == pytest.approx(leg.start_km, abs=0.02)
        assert pieces[-1].end_km == pytest.approx(leg.end_km, abs=0.02)
        assert all(p.minutes >= 5 for p in pieces)


def test_every_duration_is_rounded_to_five_minutes_and_still_adds_up(course_data):
    """A leg's time is a plan, not a promise, so it is rounded to five minutes
    -- and the pieces have to add up to the leg all the same."""
    route, plan, legs = course_data
    deck = build_mobile_deck(route, plan, legs)
    for card, leg in zip(deck.cards, legs):
        assert card.minutes % 5 == 0
        assert abs(card.minutes - leg.hours * 60) <= 2.5
        assert sum(p.minutes for p in card.pieces) == card.minutes
        assert all(p.minutes >= 5 for p in card.pieces)
        assert all(p.minutes % 5 == 0 for p in card.pieces)


# --- the hero says how long, how much and how hard -------------------------


def test_the_hero_leads_with_how_long_it_takes_not_when_you_arrive(full_deck, full_html):
    """The runner is ahead or behind from the first station on, which makes an
    arrival time wrong all day. How long the leg takes survives being late."""
    card = full_deck.cards[0]
    assert card.duration_str == "2h 55m"
    assert card.summary_str == "12.0 km · ↑1,627 ↓0 m"
    first = _words(_article(full_html, 0))
    assert "To Pass Creek" in first
    assert "~2h 55m moving" in first
    assert "Arrive" not in full_html


def test_the_plans_clock_is_a_small_yardstick_under_the_hero(full_deck, full_html):
    """The planned times came back as a reference, not a promise: the runner
    reads the watch against them to see whether they are ahead or behind.
    They stay small and last, so the duration is still the number to read."""
    for i, card in enumerate(full_deck.cards):
        want = f"Plan {card.start_clock:%H:%M} → {card.end_clock:%H:%M}"
        assert card.plan_str == want
        hero = _words(_article(full_html, i)).split('<div class="hero">')[1].split("</div></div>")[0]
        assert hero.endswith(f'<div class="plan">{want}')
        assert hero.index('class="dur"') < hero.index('class="plan"')
    assert full_deck.cards[0].plan_str == "Plan 08:00 → 10:54"
    css = dict(_css_rules(full_html))
    assert css[".plan"]["font-size"] == ["13px"]


def test_the_cutoff_is_the_race_rule_without_the_plans_arithmetic(full_deck, full_html):
    """The cutoff is a fact of the race and stays. The spare beside it was the
    gap to a planned arrival, so it decayed with every minute lost."""
    by_leg = {c.leg_index: c for c in full_deck.cards}
    assert by_leg[5].cutoff_line == "Cutoff 03:30"
    assert by_leg[1].cutoff_line is None
    cards = " ".join(_article(full_html, i) for i in range(len(full_deck.cards)))
    assert "spare" not in cards and "arrives" not in cards and "Arrive" not in cards


def test_the_hero_says_how_hard_this_leg_is_against_the_others(full_deck):
    """Effort rank compares each leg against the others by distance + climb/100."""
    by_leg = {c.leg_index: c for c in full_deck.cards}
    assert by_leg[3].effort_str == "Hardest of the 8 legs"
    assert by_leg[1].effort_str == "2nd hardest of the 8 legs"
    assert by_leg[2].effort_str == "Easiest of the 8 legs"


def test_the_median_leg_is_called_the_middle_one_not_the_easy_one(full_deck):
    """Middle-ranked legs use '4th hardest' / '4th easiest', never '5th easiest'."""
    by_leg = {c.leg_index: c for c in full_deck.cards}
    assert by_leg[5].effort_str == "4th hardest of the 8 legs"
    assert by_leg[4].effort_str == "4th easiest of the 8 legs"


def test_the_hero_names_the_steepest_ground_in_each_direction(full_deck):
    by_leg = {c.leg_index: c for c in full_deck.cards}
    assert by_leg[1].steepest_str == "Steepest ↑14% for 12.0 km"
    assert by_leg[4].steepest_str.startswith("Steepest ↑")
    assert "· ↓" in by_leg[4].steepest_str


def test_the_progress_line_counts_the_climbing_left(full_deck, alpine_route):
    """Remaining climb decreases cleanly across the cards."""
    total_km = alpine_route.dist[-1] / 1000.0
    assert full_deck.cards[0].progress_str.startswith(f"km 0.0 of {total_km:.1f} · ")
    assert "still to climb" in full_deck.cards[0].progress_str
    assert full_deck.cards[-1].progress_str == f"km {full_deck.cards[-1].start_km:.1f} of {total_km:.1f} · 172 m still to climb"


def test_the_weather_names_the_place_not_the_hour(full_deck):
    """Where the cold is, is a fact about the course. When you are there is
    the plan's guess."""
    line = full_deck.cards[0].weather_line
    assert line.startswith("Coldest 2,727 m · ")
    assert "10:" not in line and "11:" not in line


# --- the card in the order it is read --------------------------------------


def test_the_profile_comes_before_the_fuel_and_the_pieces(full_html):
    """The shape of the ground is the first thing worth seeing, so it sits
    under the hero rather than below two blocks of text."""
    first = _article(full_html, 0)
    assert first.index('class="prof"') < first.index('class="go"')
    assert first.index('class="go"') < first.index('class="pieces"')


def test_a_piece_row_carries_its_distance_vertical_grade_and_time(full_deck, full_html):
    first = _words(_article(full_html, 0))
    p = full_deck.cards[0].pieces[0]
    assert "Piece by piece" in first
    assert "Climb" in first
    assert f"{p.distance_km:.1f} km" in first
    assert f"↑{round(p.ascent_m):,} m" in first
    assert f"{round(p.grade_pct)}%" in first
    assert f"to {p.end_ele_m:,} m" in first
    assert "Hour by hour" not in full_html
    assert 'class="hr-row' not in full_html


def test_the_profile_numbers_its_pieces_and_drops_the_clock(alpine_route, alpine_plan, alpine_legs):
    """The ticks used to be plan hours, which put the clock back on the card.
    The marks now match the numbered rows underneath."""
    for leg in alpine_legs:
        pieces = slice_leg_pieces(leg, alpine_plan, alpine_route)
        svg = generate_leg_svg(leg, alpine_route, pieces)
        assert svg.count('class="pb"') == len(pieces) - 1
        assert 'class="hr"' not in svg
        assert 'class="night"' not in svg
    leg = alpine_legs[2]
    pieces3 = slice_leg_pieces(leg, alpine_plan, alpine_route)
    svg = generate_leg_svg(leg, alpine_route, pieces3)
    for n in range(1, len(pieces3) + 1):
        assert f">{n}</text>" in svg


# --- the whole course, with this leg in it ---------------------------------


def _band(svg):
    x, y, w, h = re.search(
        r'class="band" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"', svg
    ).groups()
    return float(x), float(y), float(w), float(h)


def test_every_card_shows_the_whole_course_above_its_own_leg(full_deck, full_html):
    """A leg profile on its own says nothing about where in the race you are.
    The whole course sits above it, small, with this leg picked out."""
    for i, card in enumerate(full_deck.cards):
        assert card.svg_course.startswith('<svg viewBox="0 0 320 ')
        prof = _article(full_html, i).split('<section class="prof">')[1].split("</section>")[0]
        assert prof.index('class="crs-svg"') < prof.index('class="leg-svg"')


def test_the_course_strip_picks_out_exactly_this_legs_stretch(alpine_route, alpine_legs):
    """The band is the leg's own kilometres against the whole course, so a
    short leg is a narrow band and the last one ends at the finish."""
    total_km = alpine_route.dist[-1] / 1000.0
    for leg in alpine_legs:
        x, _, w, _ = _band(generate_course_strip(leg, alpine_route))
        assert x == pytest.approx(leg.start_km / total_km * 320, abs=0.1)
        assert x + w == pytest.approx(leg.end_km / total_km * 320, abs=0.1)


def test_the_leg_is_the_same_blue_on_the_course_as_in_its_own_profile(alpine_route, alpine_legs):
    """Colour follows the entity: this leg is one thing drawn twice, so it is
    one colour in both charts, and the rest of the course is not that colour."""
    leg = alpine_legs[3]
    own = re.search(r'stroke="(#[0-9a-f]{6})" stroke-width="2.5"', generate_leg_svg(leg, alpine_route))
    strip = generate_course_strip(leg, alpine_route)
    hl = re.search(rf'<use href="#crs-l" clip-path="url\(#cc{leg.index}\)"[^>]*stroke="(#[0-9a-f]{{6}})"', strip)
    rest = re.search(r'<use href="#crs-l" fill="none" stroke="(#[0-9a-f]{6})"', strip)
    assert hl.group(1) == own.group(1)
    assert rest.group(1) != own.group(1)


def test_the_strip_is_the_band_alone_with_no_zoom_lines(alpine_route, alpine_legs):
    """Two lines ran from the band's corners down to the leg profile's edges,
    to say 'this stretch, blown up below'. They were taken out on the runner's
    word: the band already says it, and the lines were clutter on a card read
    at a glance. The strip ends at the station ticks."""
    for leg in alpine_legs:
        strip = generate_course_strip(leg, alpine_route)
        assert "<line" not in strip
        _, y, _, h = _band(strip)
        height = float(re.search(r'viewBox="0 0 320 ([\d.]+)"', strip).group(1))
        assert height - (y + h) <= 6.0, "room left below the band for lines that are gone"


def test_the_course_line_is_drawn_once_for_the_whole_deck(full_deck, full_html):
    """The course is the same on every card, so it is defined once and each
    card only points at it. Drawn nine times it would cost about 38 KB of a
    100 KB budget; referenced, each card adds a band and a clipped copy."""
    assert full_html.count('id="crs-l"') == 1
    assert full_html.count('id="crs-a"') == 1
    for i in range(len(full_deck.cards)):
        strip = re.search(r'<svg[^>]*class="crs-svg".*?</svg>', _article(full_html, i), re.S).group(0)
        assert 'href="#crs-l"' in strip
        assert "<path" not in strip


def test_the_course_marks_every_aid_station_between_start_and_finish(alpine_route, alpine_legs):
    """A tick where each leg ends, so the strip reads as legs and not as one
    long line. The start and finish are the line's own ends."""
    defs = generate_course_defs(alpine_route, alpine_legs)
    ticks = re.search(r'<g id="crs-t">(.*?)</g>', defs).group(1)
    xs = [float(v) for v in re.findall(r"M([\d.]+) ", ticks)]
    total_km = alpine_route.dist[-1] / 1000.0
    want = [leg.end_km / total_km * 320 for leg in alpine_legs[:-1]]
    assert xs == pytest.approx(want, abs=0.1)


def test_a_course_without_stations_is_one_leg_and_the_band_is_all_of_it(alpine_route, alpine_plan):
    """A GPX with no waypoints still plans, as one leg. The band is then the
    whole course and there is no station to tick."""
    legs = derive_legs(alpine_route, [], plan=alpine_plan)
    deck = build_mobile_deck(alpine_route, alpine_plan, legs)
    strip = deck.cards[0].svg_course
    x, _, w, _ = _band(strip)
    assert (x, w) == pytest.approx((0.0, 320.0), abs=0.05)
    assert "<path" not in re.search(r'<g id="crs-t">(.*?)</g>', deck.course_defs).group(1)
    assert 'id="crs-l"' in render_mobile_html(deck)
