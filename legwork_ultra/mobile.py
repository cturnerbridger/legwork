"""In-race mobile cue cards: featherweight offline touch deck.

One card per leg, read at the station before you leave it. Top to bottom it
answers the questions in the order a runner asks them: how long is this leg,
how much of it is up, and how hard is it against the rest; where it sits in
the race and what the ground looks like; what do I eat, drink and swallow on it; what is it made of,
piece by piece; and what will the weather and the light be doing.

Clock times are nearly absent by design. A runner is ahead or behind from the
first station on, so a printed arrival time is wrong all day, while a duration
survives being late. The three clocks that stay are not predictions: the
cutoff is the race's rule, the caffeine swallow is an instruction, and dark is
the sun's business.

Light mode, read-only, inline SVG, no external resources and under 100 KB --
CLAUDE.md says why each of those holds.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
import html
import json
import re
from typing import TYPE_CHECKING
import urllib.parse

import numpy as np

from .aidstations import Leg
from .climbs import find_climbs
from .crosscheck import which_way
from .pacing import Plan
from .solar import dark_fraction

if TYPE_CHECKING:
    from .climbs import Climb
    from .conditions import CourseWeather
    from .crosscheck import CrossCheck
    from .nutrition import FuelPlan, LegFuel, Spike
    from .route import Route

Darkness = list[tuple[dt.datetime, dt.datetime]]


def _whole(x: float) -> str:
    """A number to the nearest whole, thousands separated, no sign on zero.

    A plain :.0f prints -0.0 and -0.4 as '-0', which put '--0m' on a pill.
    """
    return f"{int(round(float(x))):,}"


def _signed(x: float) -> str:
    """A whole temperature with a real minus sign, and never minus zero.

    '-0' on a card read in the cold looks like a typo for something colder.
    """
    n = int(round(float(x)))
    return f"−{-n}" if n < 0 else f"{n}"


def _hm(minutes: int) -> str:
    return f"{minutes // 60}h {minutes % 60:02d}m"


def _dur(minutes: int) -> str:
    """A duration in the shortest form that is still unambiguous."""
    return _hm(minutes) if minutes >= 60 else f"{minutes}m"


def _leg_clocks(leg: Leg, plan: Plan) -> tuple[dt.datetime, dt.datetime]:
    start = leg.start_clock or plan.start_time + dt.timedelta(seconds=leg.start_seconds)
    end = leg.end_clock or plan.start_time + dt.timedelta(seconds=leg.end_seconds)
    return start, end


def _caffeine_cue(spike: Spike) -> str:
    # The swallow time is the instruction, not the time the effect is wanted.
    return f"Swallow {spike.mg:.0f} mg caffeine at {spike.swallow:%H:%M}, for {spike.name}"


def _placed_spikes(fuel_plan: FuelPlan | None) -> list[Spike]:
    """Spikes with tablets behind them. One with no units was asked for and
    never placed, because the shelf carries no tablet: nothing to take."""
    return [s for s in getattr(fuel_plan, "spikes", ()) if s.units > 0]


# --- the leg's own pieces ---------------------------------------------------

#: What a run of ground has to gain to count as a piece of a leg. Lower than
#: the report's 150 m course inventory: a leg is a tenth of the course, and a
#: 120 m climb that is noise in a course-wide list is half an hour of hiking
#: here. At 150 m two legs come back as one undifferentiated stretch.
_PIECE_MIN_GAIN_M = 100.0

#: What is left of a run where the station cuts it. Below this it is the last
#: rise into the aid station, not a piece of its own.
_PIECE_STUB_M = 50.0

#: A stretch shorter than this is not worth a row of its own on a phone.
_PIECE_STUB_KM = 0.5


@dataclass(frozen=True)
class LegPiece:
    """One stretch of a leg that does one thing: climb, descend or roll.

    A piece is what a runner plans around -- *the big climb*, *the long
    descent* -- where an hour was a bucket the ground knows nothing about.
    `grade_pct` is the net gradient and is given only on climbs and descents:
    on rolling ground it averages up and down into a number that describes
    neither.
    """

    index: int
    kind: str
    start_km: float
    end_km: float
    distance_km: float
    ascent_m: float
    descent_m: float
    minutes: int
    start_ele_m: int
    end_ele_m: int
    grade_pct: float | None = None


def _round5(minutes: float) -> int:
    """Minutes to the nearest five.

    The model predicts moving time on an assumed fatigue curve, so a card that
    says 4h 43m claims a precision nothing here has. Five minutes is honest
    and still adds up.
    """
    return int(round(float(minutes) / 5.0)) * 5


def _five_minute_shares(seconds: list[float], total_minutes: int) -> list[int]:
    """Whole five-minute units, in proportion, summing to the leg's own time.

    Largest remainder, then a pass that borrows from the longest piece for
    anything rounded away to nothing: a row saying 0m is a row nobody believes.
    """
    if not seconds:
        return []
    units = max(total_minutes // 5, 0)
    span = sum(seconds)
    shares = (
        [s / span * units for s in seconds] if span > 0
        else [units / len(seconds)] * len(seconds)
    )
    whole = [int(x) for x in shares]
    short = units - sum(whole)
    for i in sorted(range(len(shares)), key=lambda i: shares[i] - whole[i], reverse=True)[:short]:
        whole[i] += 1
    while min(whole) < 1 < max(whole):
        whole[whole.index(min(whole))] += 1
        whole[whole.index(max(whole))] -= 1
    return [w * 5 for w in whole]


def slice_leg_pieces(
    leg: Leg,
    plan: Plan,
    route: Route,
    climbs: list[Climb] | None = None,
) -> list[LegPiece]:
    """The leg cut into the climbs, descents and rolling stretches it is made of.

    The course's own runs are clipped to the leg and the gaps between them are
    rolling ground. What the station cuts off is folded into the piece beside
    it rather than left as a row of its own: a leg ends where the aid station
    is, not where the climb does.

    The per-step sums are nudged so the pieces add up to the leg exactly, and
    the times are whole five-minute units that add up to the leg's own time.
    """
    if leg.end_i <= leg.start_i:
        return []
    if climbs is None:
        climbs = find_climbs(route, min_gain_m=_PIECE_MIN_GAIN_M)

    dist, ele = route.dist, route.ele

    def at_km(km: float) -> int:
        i = int(np.searchsorted(dist, km * 1000.0, side="left"))
        return int(min(max(i, leg.start_i), leg.end_i))

    spans: list[list] = []
    cursor = leg.start_i
    for c in sorted(climbs, key=lambda c: c.start_km):
        a, b = max(at_km(c.start_km), cursor), at_km(c.end_km)
        if b <= a:
            continue
        if a > cursor:
            spans.append([cursor, a, "Rolling"])
        spans.append([a, b, "Climb" if c.is_climb else "Descent"])
        cursor = b
    if cursor < leg.end_i or not spans:
        spans.append([cursor, leg.end_i, "Rolling"])

    def rise(s) -> float:
        return float(ele[s[1]] - ele[s[0]])

    def width_km(s) -> float:
        return float(dist[s[1]] - dist[s[0]]) / 1000.0

    # A climb the station cut is not a climb any more.
    for s in spans:
        if s[2] != "Rolling" and abs(rise(s)) < _PIECE_STUB_M:
            s[2] = "Rolling"

    # Fold: a stub joins its neighbour, and neighbours doing the same thing
    # are one piece. The head of a leg has only the piece after it to join.
    while len(spans) > 1:
        for i, s in enumerate(spans):
            same = i > 0 and spans[i - 1][2] == s[2]
            stub = s[2] == "Rolling" and width_km(s) < _PIECE_STUB_KM
            if not (same or stub):
                continue
            lo, hi = (i - 1, i) if i > 0 else (i, i + 1)
            spans[lo][1] = spans[hi][1]
            if spans[lo][2] == "Rolling":
                spans[lo][2] = spans[hi][2]
            spans.pop(hi)
            break
        else:
            break

    delta = np.diff(ele)
    ups, downs, secs = [], [], []
    for a, b, _ in spans:
        steps = delta[a:b]
        ups.append(float(np.sum(steps.clip(min=0))))
        downs.append(float(-np.sum(steps.clip(max=0))))
        secs.append(max(float(plan.cumulative_seconds[b] - plan.cumulative_seconds[a]), 0.0))

    # The remainder from where the pieces split the track goes on the piece
    # with the most of each, where it is the smallest share.
    up = max(range(len(ups)), key=lambda i: ups[i])
    down = max(range(len(downs)), key=lambda i: downs[i])
    ups[up] += leg.ascent - sum(ups)
    downs[down] += leg.descent - sum(downs)

    minutes = _five_minute_shares(secs, _round5(leg.hours * 60.0))
    pieces: list[LegPiece] = []
    for n, ((a, b, kind), gain, loss, mins) in enumerate(zip(spans, ups, downs, minutes), 1):
        km0, km1 = float(dist[a]) / 1000.0, float(dist[b]) / 1000.0
        z0, z1 = float(ele[a]), float(ele[b])
        run = (km1 - km0) * 1000.0
        pieces.append(LegPiece(
            index=n,
            kind=kind,
            start_km=km0,
            end_km=km1,
            distance_km=km1 - km0,
            ascent_m=gain,
            descent_m=loss,
            minutes=mins,
            start_ele_m=int(round(z0)),
            end_ele_m=int(round(z1)),
            grade_pct=None if kind == "Rolling" or run <= 0 else (z1 - z0) / run * 100.0,
        ))
    return pieces


# --- the profile -----------------------------------------------------------

_W, _H = 320, 124
_TOP, _BOTTOM = 20.0, 92.0  # the plot band; labels live above and below it
_ELE_FLOOR = 108.0  # elevation labels never enter the numbers' band
_PIECE_BASELINE = 120.0
_CHAR_W = 7.2  # a 13 px digit, for collision estimates only
_LINE = "#0369a1"


def _box(x0: float, x1: float, baseline: float) -> tuple[float, float, float, float]:
    return (x0, x1, baseline - 10.0, baseline + 3.0)


def _hits(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def generate_leg_svg(
    leg: Leg,
    route: Route,
    pieces: list[LegPiece] | None = None,
) -> str:
    """The leg's elevation against distance, as a small inline SVG.

    Labels its start, high and end in metres -- the numbers you check against
    a watch -- and, given the leg's pieces, divides the line where they divide
    and numbers each one to match the rows underneath. The ticks used to be
    plan hours, which put a clock back on a card that has no use for one.
    """
    empty = f'<svg viewBox="0 0 {_W} {_H}" class="leg-svg" aria-hidden="true"></svg>'
    dist = route.dist[leg.start_i:leg.end_i + 1]
    ele = route.ele[leg.start_i:leg.end_i + 1]
    if len(dist) < 2 or dist[-1] <= dist[0]:
        return empty
    d0, d1 = float(dist[0]), float(dist[-1])
    k = int(np.argmax(ele))

    # Sampled against distance, with the true high point kept: sampling by
    # index put the peak wherever the GPS logged densely, or missed it.
    ds = np.linspace(d0, d1, 80)
    at = int(np.searchsorted(ds, dist[k]))
    ds = np.insert(ds, at, dist[k])
    zs = np.interp(ds, dist, ele)
    zs[0], zs[at], zs[-1] = ele[0], ele[k], ele[-1]

    zmin, zmax = float(ele.min()), float(ele[k])
    span = max(zmax - zmin, 1.0)

    def x_of(d):
        return (np.asarray(d, dtype=float) - d0) / (d1 - d0) * _W

    xs = x_of(ds)
    ys = _BOTTOM - (zs - zmin) / span * (_BOTTOM - _TOP)
    line = "M" + " ".join(f"{x:.1f} {y:.1f}" for x, y in zip(xs, ys))
    area = f"{line} {_W} {_BOTTOM:.0f} 0 {_BOTTOM:.0f}Z"

    parts: list[str] = [
        f'<svg viewBox="0 0 {_W} {_H}" class="leg-svg" aria-hidden="true">'
        f'<defs><linearGradient id="g{leg.index}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0" stop-color="{_LINE}" stop-opacity=".22"/>'
        f'<stop offset="1" stop-color="{_LINE}" stop-opacity=".03"/>'
        f"</linearGradient></defs>"
    ]

    # The piece divisions first, so the line and its labels draw over them.
    for p in (pieces or [])[:-1]:
        x = float(x_of(p.end_km * 1000.0))
        parts.append(
            f'<line class="pb" x1="{x:.1f}" x2="{x:.1f}" y1="{_TOP:.0f}" y2="{_BOTTOM:.0f}" '
            f'stroke="#94a3b8" stroke-dasharray="2 3"/>'
        )

    parts.append(f'<path d="{area}" fill="url(#g{leg.index})"/>')
    parts.append(
        f'<path d="{line}" fill="none" stroke="{_LINE}" stroke-width="2.5" '
        f'stroke-linejoin="round" stroke-linecap="round"/>'
    )

    # Elevation labels. The high label sits centred over the peak; the start
    # and end labels sit over the line at their own edge, or under it if the
    # high label is in the way.
    boxes: list[tuple[float, float, float, float]] = []
    labels: list[str] = []

    def label(x: float, baseline: float, text: str, anchor: str) -> None:
        anchor_attr = "" if anchor == "start" else f' text-anchor="{anchor}"'
        labels.append(f'<text class="el" x="{x:.1f}" y="{baseline:.1f}"{anchor_attr}>{text}</text>')

    if 0 < k < len(ele) - 1:
        text = f"{_whole(ele[k])} m"
        w = len(text) * _CHAR_W
        cx = min(max(float(x_of(dist[k])), w / 2), _W - w / 2)
        baseline = _TOP - 8.0
        boxes.append(_box(cx - w / 2, cx + w / 2, baseline))
        label(cx, baseline, text, "middle")

    for z, left in ((ele[0], True), (ele[-1], False)):
        text = f"{_whole(z)} m"
        w = len(text) * _CHAR_W
        x0, x1 = (0.0, w) if left else (_W - w, float(_W))
        under = ys[(xs >= x0) & (xs <= x1)]
        above = max(float(under.min()) - 6.0, 12.0)
        box = _box(x0, x1, above)
        if any(_hits(box, b) for b in boxes):
            below = min(float(under.max()) + 16.0, _ELE_FLOOR)
            box = _box(x0, x1, below)
            above = below
        boxes.append(box)
        label(0.0 if left else float(_W), above, text, "start" if left else "end")

    # The piece numbers sit in a band of their own under the plot, so they
    # never have to dodge an elevation label. One is dropped only where its
    # piece is too narrow to hold a digit.
    for p in pieces or []:
        a, b = float(x_of(p.start_km * 1000.0)), float(x_of(p.end_km * 1000.0))
        if b - a >= 10.0:
            labels.append(
                f'<text class="pn" x="{(a + b) / 2:.1f}" y="{_PIECE_BASELINE:.0f}" '
                f'text-anchor="middle">{p.index}</text>'
            )

    parts.append(f'<circle cx="{xs[0]:.1f}" cy="{ys[0]:.1f}" r="3" fill="#0f172a"/>')
    parts.append(f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="3" fill="#0f172a"/>')
    parts.append(f'<circle class="pk" cx="{xs[at]:.1f}" cy="{ys[at]:.1f}" r="4" fill="{_LINE}"/>')
    parts.extend(labels)
    parts.append("</svg>")
    return "".join(parts)


# --- the whole course, with this leg in it ----------------------------------

# The strip is the leg profile's width and ends just under its station ticks.
_C_TOP, _C_BOTTOM = 3.0, 34.0
_C_TICK = 4.0
_CH = 40
_C_SAMPLES = 161  # one every 2 units across 320: finer than a phone can show
_C_GREY = "#64748b"


def generate_course_defs(route: Route, legs: list[Leg]) -> str:
    """The whole course, drawn once for every card to point at.

    Three pieces the strips reference by id: the area under the line, the
    line, and a tick where each leg ends. The course is the same on every card,
    so defining it nine times would spend over a third of the deck's budget
    saying one thing.
    """
    dist, ele = route.dist, route.ele
    total = float(dist[-1])
    if len(dist) < 2 or total <= 0:
        return '<path id="crs-a" d=""/><path id="crs-l" d=""/><g id="crs-t"></g>'
    ds = np.linspace(0.0, total, _C_SAMPLES)
    zs = np.interp(ds, dist, ele)
    zmin, span = float(zs.min()), max(float(zs.max() - zs.min()), 1.0)
    xs = ds / total * _W
    ys = _C_BOTTOM - (zs - zmin) / span * (_C_BOTTOM - _C_TOP)
    line = "M" + " ".join(f"{x:.1f} {y:.1f}" for x, y in zip(xs, ys))
    area = f"{line} {_W} {_C_BOTTOM:.0f} 0 {_C_BOTTOM:.0f}Z"
    ticks = "".join(
        f"M{float(dist[leg.end_i]) / total * _W:.1f} {_C_BOTTOM:.0f}v{_C_TICK:.0f}"
        for leg in legs[:-1]
    )
    tick_path = f'<path d="{ticks}"/>' if ticks else ""
    return (
        f'<path id="crs-a" d="{area}"/>'
        f'<path id="crs-l" d="{line}"/>'
        f'<g id="crs-t">{tick_path}</g>'
    )


def generate_course_strip(leg: Leg, route: Route) -> str:
    """Where this leg sits in the race: the whole course, small, with the leg
    shaded and drawn in the leg profile's own colour.

    Holds no geometry of its own beyond the band: the line is the one
    `generate_course_defs` drew, clipped to the leg for the highlight.
    There are no zoom lines from the band to the profile below. They were
    tried and taken out: the band already says which stretch it is.
    """
    total = float(route.dist[-1])
    a = float(route.dist[leg.start_i]) / total * _W if total > 0 else 0.0
    b = float(route.dist[leg.end_i]) / total * _W if total > 0 else float(_W)
    w = b - a
    cid = f"cc{leg.index}"
    return (
        f'<svg viewBox="0 0 {_W} {_CH}" class="crs-svg" aria-hidden="true">'
        f'<defs><clipPath id="{cid}"><rect x="{a:.1f}" y="0" width="{w:.1f}" height="{_C_BOTTOM:.0f}"/>'
        "</clipPath></defs>"
        '<use href="#crs-a" fill="#e2e8f0"/>'
        f'<rect class="band" x="{a:.1f}" y="0" width="{w:.1f}" height="{_C_BOTTOM:.0f}" '
        f'fill="{_LINE}" fill-opacity=".14"/>'
        f'<use href="#crs-l" fill="none" stroke="{_C_GREY}" stroke-width="1.5" stroke-linejoin="round"/>'
        f'<use href="#crs-l" clip-path="url(#{cid})" fill="none" stroke="{_LINE}" '
        'stroke-width="2.5" stroke-linejoin="round"/>'
        f'<use href="#crs-t" fill="none" stroke="{_C_GREY}" stroke-width="1.5"/>'
        "</svg>"
    )


# --- the deck ---------------------------------------------------------------


@dataclass(frozen=True)
class MobileCard:
    """Complete cue card for one aid-station leg.

    The `*_str`, `*_line`, `*_note` and `*_cue` fields are the card's words,
    fixed here so the renderer only lays them out. Notes are flags said in
    words: colour follows the entity, never its value.
    """

    leg_index: int
    total_legs: int
    start_name: str
    end_name: str
    start_km: float
    end_km: float
    distance_km: float
    ascent_m: float
    descent_m: float
    start_clock: dt.datetime
    end_clock: dt.datetime
    minutes: int
    duration_str: str
    effort_str: str | None
    steepest_str: str | None
    gate_str: str | None
    cutoff_line: str | None
    progress_str: str
    summary_str: str
    plan_str: str
    svg_course: str
    svg_profile: str
    carried_items: list[tuple[int, str]]
    eat_items: list[tuple[int, str]]
    eat_every_min: int | None
    drink_str: str | None
    mix_note: str | None
    target_carbs_g: float
    carbs_per_hour: float
    sodium_mg_per_hour: float
    sodium_note: str | None
    caffeine_cues: list[str]
    light_cue: str | None
    weather_line: str | None
    weather_note: str | None
    check_note: str | None
    pieces: list[LegPiece]
    min_ele_m: int
    max_ele_m: int


@dataclass(frozen=True)
class MobileDeck:
    """Collection of mobile cards for the course."""

    title: str
    total_distance_km: float
    total_ascent_m: float
    target_hours: float
    cards: list[MobileCard]
    course_defs: str


def _sachets(n: int) -> str:
    return f"{n} sachet" if n == 1 else f"{n} sachets"


def _fuel_words(lf: LegFuel, band: tuple[float, float]) -> dict:
    """What the leg's allocation says on the card, in the runner's words."""
    items = [(n, p) for p, n in lf.items if n > 0]
    drunk = round(lf.fluid_ml, -1)
    # The sachets are counted in the eat list with the rest of the pack's
    # fuel; beside the volume they were easy to miss.
    drink = [f"Drink ~{drunk:,.0f} ml this leg"] if lf.fluid_ml > 0 else []
    if lf.mix_units == 0:
        drink.append("plain water")

    mix_note = None
    if lf.concentration_flag:
        verb = "wants" if lf.mix_units == 1 else "want"
        mix_note = (
            f"{_sachets(lf.mix_units)} {verb} {lf.mix_ml:,.0f} ml; this leg drinks "
            f"~{drunk:,.0f} ml, so the mix will be strong"
        )

    # A clock to eat by. Sachets are drunk and a tablet carries no
    # carbohydrate, so neither sets the pace.
    chewed = sum(n for n, p in items if p.carbs_g > 0 and not p.is_drink_mix)
    every = None
    if chewed >= 2:
        every = max(5, int(round(lf.leg.hours * 60 / chewed / 5)) * 5)

    flag = lf.sodium_flag(band)
    sodium_note = None
    if flag:
        side = "above" if flag == "high" else "below"
        sodium_note = (
            f"Sodium {lf.sodium_mg_per_hour:.0f} mg/h is {side} the "
            f"{band[0]:.0f}–{band[1]:.0f} guide"
        )

    return dict(
        carried_items=[(n, p.name) for n, p in items],
        eat_items=[(n, p.name) for n, p in items],
        eat_every_min=every,
        drink_str=" · ".join(drink),
        mix_note=mix_note,
        target_carbs_g=float(lf.carbs),
        carbs_per_hour=float(lf.carbs_per_hour),
        sodium_mg_per_hour=float(lf.sodium_mg_per_hour),
        sodium_note=sodium_note,
    )


_NO_FUEL = dict(
    carried_items=[], eat_items=[], eat_every_min=None, drink_str=None,
    mix_note=None, target_carbs_g=0.0, carbs_per_hour=0.0,
    sodium_mg_per_hour=0.0, sodium_note=None,
)


def _light_cue(start: dt.datetime, end: dt.datetime, dark: Darkness | None) -> str | None:
    """When the head torch goes on or off within the leg, as a clock time.

    The intervals are clipped to the race window, so the last one ends at the
    finish rather than at dawn; a leg that runs to it is dark all leg.
    """
    if not dark or end <= start:
        return None
    if dark_fraction(start, end, dark) >= 1.0 - 1e-9:
        return "Dark all leg"
    for a, b in dark:
        if a <= start < b:
            return f"Dark until {b:%H:%M}"
        if start < a < end:
            return f"Dark {a:%H:%M}–{b:%H:%M}" if b < end else f"Dark from {a:%H:%M}"
    return None


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _effort_words(rank: int, total: int) -> str | None:
    """Where this leg sits among the rest.

    The rank is by effort-km -- distance plus climbing over a hundred -- which
    is the runner's own arithmetic rather than the model's, so it says nothing
    about the fatigue curve or the calibration. It is a rank, not a score:
    relative to this course only, which is what a station asks.
    """
    if total < 2:
        return None
    if rank == 1:
        return f"Hardest of the {total} legs"
    if rank == total:
        return f"Easiest of the {total} legs"
    if rank * 2 == total + 1:
        # The median leg is 5th of 9 from either end; calling it the fifth
        # easiest reads as a soft leg when it is exactly the average one.
        return f"Middle of the {total} legs"
    if rank * 2 <= total:
        return f"{_ordinal(rank)} hardest of the {total} legs"
    return f"{_ordinal(total - rank + 1)} easiest of the {total} legs"


def _steepest_words(pieces: list[LegPiece]) -> str | None:
    """The steepest ground in each direction, with how much of it there is.

    Effort-km cannot see a short brutal leg: leg 6 is the smallest on the
    course and goes up at 22% and down at 20%. The gradient can.
    """
    parts = []
    for kind, arrow in (("Climb", "↑"), ("Descent", "↓")):
        runs = [p for p in pieces if p.kind == kind and p.grade_pct is not None]
        if runs:
            p = max(runs, key=lambda p: abs(p.grade_pct))
            parts.append(f"{arrow}{abs(p.grade_pct):.0f}% for {p.distance_km:.1f} km")
    return f"Steepest {' · '.join(parts)}" if parts else None


def _weather_words(leg: Leg, cw: CourseWeather) -> tuple[str | None, str | None]:
    """The leg's own coldest point: where it is, and what it feels like there.

    Where the cold is, is a fact about the course; when you are there is the
    plan's guess, so the height stays on the line and the hour does not.
    """
    on_leg = (cw.km >= leg.start_km) & (cw.km <= leg.end_km) & np.isfinite(cw.feels_c)
    if not on_leg.any():
        return None, None
    k = np.flatnonzero(on_leg)[int(np.argmin(cw.feels_c[on_leg]))]
    air, feels = _signed(cw.air_c[k]), _signed(cw.feels_c[k])
    temp = f"{air} °C" if feels == air else f"{air} °C, feels {feels} °C"
    line = f"Coldest {_whole(cw.ele[k])} m · {temp} · wind {_whole(cw.wind_kmh[k])} km/h"
    if not cw.adjusted:
        line += " · not height-adjusted"
    note = "Feels below freezing" if int(round(float(cw.feels_c[k]))) < 0 else None
    return line, note


def _doubt_words(start: dt.datetime, end: dt.datetime,
                 check: CrossCheck) -> str | None:
    """Whether other models doubt the forecast this leg is read from, and
    which way. The whole leg, not its coldest moment: a paste too warm
    anywhere on it could be hiding a colder point than the one named."""
    doubt = check.disagreements_between(start, end)
    if not doubt:
        return None
    way = which_way(doubt)
    return f"Other models read {way}" if way else "Other models disagree"


def build_mobile_deck(
    route: Route,
    plan: Plan,
    legs: list[Leg],
    fuel_plan: FuelPlan | None = None,
    conditions: CourseWeather | None = None,
    dark: Darkness | None = None,
    title: str = "Race pacing plan",
    crosscheck: CrossCheck | None = None,
) -> MobileDeck:
    """Build the structured deck of mobile cue cards.

    `crosscheck` flags, under the weather, every leg that reads the forecast
    where other models disagree with it.
    """
    total_km = float(route.dist[-1]) / 1000.0
    fuel_by_leg = {lf.leg.index: lf for lf in fuel_plan.legs} if fuel_plan else {}
    spikes = _placed_spikes(fuel_plan)
    cards: list[MobileCard] = []

    # One detection for the whole deck: the runs are a property of the course,
    # and each leg keeps the part of them that falls inside it.
    runs = find_climbs(route, min_gain_m=_PIECE_MIN_GAIN_M)

    effort = {leg.index: leg.distance_km + leg.ascent / 100.0 for leg in legs}
    rank = {
        leg.index: i + 1
        for i, leg in enumerate(sorted(legs, key=lambda l: effort[l.index], reverse=True))
    }

    for i, leg in enumerate(legs):
        start_clock, end_clock = _leg_clocks(leg, plan)
        minutes = _round5(leg.hours * 60.0)
        pieces = slice_leg_pieces(leg, plan, route, runs)

        # The cutoff is the race's own rule and stays. The spare beside it was
        # the gap to a planned arrival, so it decayed with every minute lost.
        gate_str = cutoff_line = None
        gate = leg.end_station.gate if leg.end_station else None
        if gate is not None:
            gate_str = f"{gate:%H:%M}"
            cutoff_line = f"Cutoff {gate_str}"

        lf = fuel_by_leg.get(leg.index)
        fuel = _fuel_words(lf, fuel_plan.targets.sodium_band) if lf else _NO_FUEL

        weather_line = weather_note = check_note = None
        if conditions is not None:
            weather_line, weather_note = _weather_words(leg, conditions)
            if crosscheck is not None:
                check_note = _doubt_words(start_clock, end_clock, crosscheck)

        ele = route.ele[leg.start_i:leg.end_i + 1]
        cards.append(MobileCard(
            leg_index=leg.index,
            total_legs=len(legs),
            start_name=leg.start_name,
            end_name=leg.end_name,
            start_km=leg.start_km,
            end_km=leg.end_km,
            distance_km=leg.distance_km,
            ascent_m=leg.ascent,
            descent_m=leg.descent,
            start_clock=start_clock,
            end_clock=end_clock,
            minutes=minutes,
            duration_str=_hm(minutes),
            effort_str=_effort_words(rank[leg.index], len(legs)),
            steepest_str=_steepest_words(pieces),
            gate_str=gate_str,
            cutoff_line=cutoff_line,
            progress_str=(
                f"km {leg.start_km:.1f} of {total_km:.1f} · "
                f"{_whole(sum(l.ascent for l in legs[i:]))} m still to climb"
            ),
            summary_str=(
                f"{leg.distance_km:.1f} km · ↑{_whole(leg.ascent)} ↓{_whole(leg.descent)} m"
            ),
            plan_str=f"Plan {start_clock:%H:%M} → {end_clock:%H:%M}",
            svg_course=generate_course_strip(leg, route),
            svg_profile=generate_leg_svg(leg, route, pieces),
            caffeine_cues=[
                _caffeine_cue(s) for s in spikes if start_clock <= s.swallow < end_clock
            ],
            light_cue=_light_cue(start_clock, end_clock, dark),
            weather_line=weather_line,
            weather_note=weather_note,
            check_note=check_note,
            pieces=pieces,
            min_ele_m=int(round(float(ele.min()))) if len(ele) else 0,
            max_ele_m=int(round(float(ele.max()))) if len(ele) else 0,
            **fuel,
        ))

    return MobileDeck(
        title=title,
        total_distance_km=total_km,
        total_ascent_m=float(np.sum(np.diff(route.ele).clip(min=0))),
        target_hours=plan.target_hours,
        cards=cards,
        course_defs=generate_course_defs(route, legs),
    )


# --- the page ---------------------------------------------------------------

# Four type sizes, two text colours, both at least 7:1 on white: in alpine sun
# anything lighter vanishes. No @media -- the deck has one layout, the phone's.
_CSS = """
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%;width:100%;background:#ffffff;color:#0f172a;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;font-size:15px;line-height:1.4;font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased;-webkit-tap-highlight-color:transparent;overflow:hidden}
#app{display:flex;flex-direction:column;height:100vh;height:100dvh;width:100%}
.sprite{position:absolute;width:0;height:0;overflow:hidden}
.ic{width:20px;height:20px;flex:none;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.mini{width:14px;height:14px;vertical-align:-2px;margin-right:2px}
.top{display:flex;align-items:center;gap:6px;height:60px;padding:0 8px;border-bottom:1px solid #cbd5e1;flex-shrink:0}
.nav-btn{width:48px;height:48px;display:flex;align-items:center;justify-content:center;background:#f1f5f9;color:#0f172a;border:1px solid #cbd5e1;border-radius:10px;cursor:pointer;touch-action:manipulation;flex:none}
.nav-btn .ic{width:24px;height:24px}
.nav-btn:disabled{opacity:.3}
.leg-badge{flex:1;text-align:center;font-size:15px;font-weight:700;color:#0f172a;white-space:nowrap}
.wake-btn{min-height:48px;padding:0 10px;background:#ffffff;color:#0f172a;border:1px solid #cbd5e1;border-radius:10px;font-size:13px;font-weight:700;white-space:nowrap;cursor:pointer;touch-action:manipulation;flex:none}
.wake-btn[aria-pressed="true"]{background:#0f172a;color:#ffffff;border-color:#0f172a}
.card-viewport{flex:1;min-height:0;position:relative;overflow:hidden;overflow:clip}
.deck-track{display:flex;height:100%;transition:transform .25s cubic-bezier(.16,1,.3,1);will-change:transform}
.mobile-card{flex:0 0 100%;width:100%;height:100%;overflow-y:auto;-webkit-overflow-scrolling:touch;overscroll-behavior:contain;padding:16px 16px 32px}
.hero{padding-bottom:8px}
.progress{font-size:13px;color:#334155}
.to{font-size:20px;font-weight:700;line-height:1.25;color:#0f172a;margin-top:10px}
.from{font-size:13px;color:#334155}
.dur{font-size:32px;font-weight:700;line-height:1.1;color:#0f172a;margin-top:6px}
.summary{margin-top:2px;font-weight:700;color:#0f172a}
.hard{margin-top:6px;color:#334155}
.steep{font-size:13px;color:#334155}
.cutoff{margin-top:6px;font-weight:700;color:#0f172a}
.plan{font-size:13px;color:#334155}
.sec{font-size:13px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:#334155;margin-bottom:4px}
.go{border:2px solid #0f172a;border-radius:12px;padding:12px}
.row,.go-caf{display:flex;gap:12px;align-items:flex-start;padding:10px 0;border-top:1px solid #e2e8f0}
.go>.sec+*{border-top:0;padding-top:4px}
.row>div,.go-caf>div{flex:1;min-width:0}
.go-caf{font-weight:700}
.eat{list-style:none;display:flex;flex-wrap:wrap;gap:2px 16px;margin:4px 0}
.eat b{font-size:20px;margin-right:4px}
.sub{font-size:13px;color:#334155}
.flag{margin-top:6px;padding-left:8px;border-left:3px solid #0f172a;font-weight:700;color:#0f172a}
.prof{margin-top:16px}
.crs-svg{display:block;width:100%;height:auto;margin-top:4px}
.leg-svg{display:block;width:100%;height:auto;overflow:visible;margin-top:4px}
.leg-svg text{fill:#334155;font-size:13px;paint-order:stroke;stroke:#ffffff;stroke-width:3px;stroke-linejoin:round}
.leg-svg .el{fill:#0f172a;font-weight:700}
.leg-svg .pn{fill:#334155;font-weight:700}
.pieces,.cond{margin-top:24px}
.pc-list{list-style:none}
.pc{display:flex;gap:12px;padding:10px 0;border-top:1px solid #e2e8f0}
.pc-n{width:26px;height:26px;flex:none;display:flex;align-items:center;justify-content:center;border:2px solid #0f172a;border-radius:50%;font-size:13px;font-weight:700}
.pc-main{flex:1;min-width:0}
.pc-head{font-weight:700;margin-bottom:4px}
.vb{display:flex;align-items:center;gap:8px}
.up,.dn{width:72px;flex:none;font-weight:700;color:#0f172a}
.trk{flex:1;height:8px;background:#e2e8f0;border-radius:4px;overflow:hidden}
.bu,.bd{display:block;height:100%;border-radius:4px}
.bu{background:#b45309}
.bd{background:#0f766e}
.pc-meta{font-size:13px;color:#334155;margin-top:2px}
.leg-bar{display:flex;gap:4px;padding:6px 8px calc(6px + env(safe-area-inset-bottom));border-top:1px solid #cbd5e1;flex-shrink:0}
.leg-seg{flex:1;min-width:32px;height:48px;background:#ffffff;color:#0f172a;border:1px solid #cbd5e1;border-radius:8px;font-size:15px;font-weight:700;cursor:pointer;touch-action:manipulation}
.leg-seg.done{background:#e2e8f0}
.leg-seg.current{background:#0f172a;color:#ffffff;border-color:#0f172a}
"""

# Line icons drawn once and referenced: emoji render differently on every
# phone, and some not at all.
_ICONS = (
    '<symbol id="i-drop" viewBox="0 0 24 24"><path d="M12 3c3.5 4.6 6 8.1 6 11a6 6 0 0 1-12 0c0-2.9 2.5-6.4 6-11z"/></symbol>'
    '<symbol id="i-food" viewBox="0 0 24 24"><path d="M6 3v6a2 2 0 0 0 4 0V3M8 11v10M17 21V3c-2.2 1.4-3.5 4-3.5 7.5V14H17"/></symbol>'
    '<symbol id="i-bolt" viewBox="0 0 24 24"><path d="M13 2 4 14h7l-1 8 9-12h-7z"/></symbol>'
    '<symbol id="i-moon" viewBox="0 0 24 24"><path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z"/></symbol>'
    '<symbol id="i-therm" viewBox="0 0 24 24"><path d="M10 14V5a2 2 0 0 1 4 0v9a4 4 0 1 1-4 0z"/></symbol>'
    '<symbol id="i-chev-l" viewBox="0 0 24 24"><path d="M15 5l-7 7 7 7"/></symbol>'
    '<symbol id="i-chev-r" viewBox="0 0 24 24"><path d="M9 5l7 7-7 7"/></symbol>'
)

_JS = """
(function () {
  var total = __TOTAL__;
  var current = 0;
  var viewport = document.getElementById('viewport');
  var track = document.getElementById('deck-track');
  var prevBtn = document.getElementById('prev-btn');
  var nextBtn = document.getElementById('next-btn');
  var badge = document.getElementById('leg-badge');
  var cards = document.querySelectorAll('.mobile-card');
  var segs = document.querySelectorAll('.leg-seg');
  var STORAGE_KEY = 'legwork_mobile_leg_' + '__SLUG__';

  function getSavedLeg() {
    try {
      var idx = parseInt(localStorage.getItem(STORAGE_KEY), 10);
      if (!isNaN(idx) && idx >= 0 && idx < total) return idx;
    } catch (e) {}
    return 0;
  }
  function saveLeg(idx) {
    try { localStorage.setItem(STORAGE_KEY, String(idx)); } catch (e) {}
  }

  function show(idx) {
    current = Math.max(0, Math.min(total - 1, idx));
    if (track) track.style.transform = 'translateX(-' + (current * 100) + '%)';
    if (prevBtn) prevBtn.disabled = current === 0;
    if (nextBtn) nextBtn.disabled = current === total - 1;
    if (badge) badge.textContent = 'Leg ' + (current + 1) + ' of ' + total;
    segs.forEach(function (s, i) {
      s.classList.toggle('done', i < current);
      s.classList.toggle('current', i === current);
      if (i === current) s.setAttribute('aria-current', 'step');
      else s.removeAttribute('aria-current');
    });
    cards.forEach(function (c, i) {
      c.inert = i !== current;
      if (i === current) c.scrollTop = 0;
    });
    saveLeg(current);
  }

  // The track moves by transform alone. Anything that scrolls the viewport
  // sideways -- focus landing in a hidden card -- would put the transform and
  // the visible card out of step, so the viewport never keeps a scroll.
  if (viewport) viewport.addEventListener('scroll', function () { viewport.scrollLeft = 0; });

  if (prevBtn) prevBtn.addEventListener('click', function () { show(current - 1); });
  if (nextBtn) nextBtn.addEventListener('click', function () { show(current + 1); });
  segs.forEach(function (s) {
    s.addEventListener('click', function () {
      var idx = parseInt(s.getAttribute('data-leg-index'), 10);
      if (!isNaN(idx)) show(idx);
    });
  });

  var startX = 0, startY = 0, curX = 0, curY = 0, touching = false;
  document.addEventListener('touchstart', function (e) {
    if (e.touches.length !== 1) return;
    startX = curX = e.touches[0].clientX;
    startY = curY = e.touches[0].clientY;
    touching = true;
  }, { passive: true });
  document.addEventListener('touchmove', function (e) {
    if (!touching || e.touches.length !== 1) return;
    curX = e.touches[0].clientX;
    curY = e.touches[0].clientY;
  }, { passive: true });
  document.addEventListener('touchend', function () {
    if (!touching) return;
    touching = false;
    var dx = curX - startX, dy = curY - startY;
    if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(dy)) show(current + (dx < 0 ? 1 : -1));
  }, { passive: true });

  document.addEventListener('keydown', function (e) {
    if (e.key === 'ArrowLeft') show(current - 1);
    else if (e.key === 'ArrowRight') show(current + 1);
  });

  // Keep awake. The browser drops the lock whenever the page is hidden, so
  // what the runner asked for is remembered apart from the lock itself.
  var wakeBtn = document.getElementById('wake-btn');
  var wakeState = document.getElementById('wake-state');
  var wakeLock = null, wantAwake = false;
  function showWake(on) {
    if (wakeBtn) wakeBtn.setAttribute('aria-pressed', on ? 'true' : 'false');
    if (wakeState) wakeState.textContent = on ? 'on' : 'off';
  }
  async function lock() {
    try {
      wakeLock = await navigator.wakeLock.request('screen');
      wakeLock.addEventListener('release', function () {
        wakeLock = null;
        if (document.visibilityState === 'visible') { wantAwake = false; showWake(false); }
      });
      showWake(true);
    } catch (e) {
      wakeLock = null; wantAwake = false; showWake(false);
    }
  }
  if (wakeBtn) wakeBtn.addEventListener('click', function () {
    if (!('wakeLock' in navigator)) { if (wakeState) wakeState.textContent = 'n/a'; return; }
    if (wantAwake) {
      wantAwake = false;
      if (wakeLock) wakeLock.release();
      wakeLock = null;
      showWake(false);
    } else {
      wantAwake = true;
      lock();
    }
  });
  document.addEventListener('visibilitychange', function () {
    if (wantAwake && wakeLock === null && document.visibilityState === 'visible') lock();
  });

  if ('serviceWorker' in navigator) {
    window.addEventListener('load', function () {
      try {
        var swScript = "self.addEventListener('install', e => self.skipWaiting()); self.addEventListener('activate', e => clients.claim()); self.addEventListener('fetch', e => e.respondWith(fetch(e.request).catch(() => caches.match(e.request))));";
        var blob = new Blob([swScript], { type: 'application/javascript' });
        navigator.serviceWorker.register(URL.createObjectURL(blob)).catch(function () {});
      } catch (e) {}
    });
  }

  show(getSavedLeg());
})();
"""


_UNIT = re.compile(r"(\d) (?=(?:\u00b0C|km/h|km|ml|mg/h|g/h|g|m|min)\b)")


def _bound(markup: str) -> str:
    """A number and its unit on one line: '-8' ending one line and '°C'
    starting the next reads as a different number."""
    return _UNIT.sub("\\1\u00a0", markup)


def _icon(name: str, cls: str = "ic") -> str:
    return f'<svg class="{cls}" aria-hidden="true"><use href="#i-{name}"/></svg>'


def _row(icon: str, body: str, cls: str = "row") -> str:
    return f'<div class="{cls}">{_icon(icon)}<div>{body}</div></div>'


def _flag(text: str | None) -> str:
    return f'<div class="flag">{html.escape(text)}</div>' if text else ""


def _hero_html(card: MobileCard) -> str:
    """How long, how far, how much up and how hard -- and not when.

    The duration is the card's one big number, because it is the only one of
    those that a runner who is an hour down can still use.
    """
    e = html.escape
    lines = [
        f'<div class="progress">{e(card.progress_str)}</div>',
        f'<div class="to">To {e(card.end_name)}</div>',
        f'<div class="from">from {e(card.start_name)}</div>',
        f'<div class="dur">~{e(card.duration_str)} moving</div>',
        f'<div class="summary">{e(card.summary_str)}</div>',
    ]
    if card.effort_str:
        lines.append(f'<div class="hard">{e(card.effort_str)}</div>')
    if card.steepest_str:
        lines.append(f'<div class="steep">{e(card.steepest_str)}</div>')
    lines.append(f'<div class="cutoff">{e(card.cutoff_line or "No cutoff")}</div>')
    # The plan's clock, small and last: not a promise but the yardstick the
    # watch is read against, to see whether you are ahead or behind.
    lines.append(f'<div class="plan">{e(card.plan_str)}</div>')
    return f'<div class="hero">{"".join(lines)}</div>'


def _go_html(card: MobileCard) -> str:
    """What to put in you between here and the next station, in one box."""
    e = html.escape
    rows: list[str] = []
    if card.drink_str:
        rows.append(_row("drop", f"<div>{e(card.drink_str)}</div>{_flag(card.mix_note)}"))
    if card.eat_items:
        head = "Eat one every ~{} min".format(card.eat_every_min) if card.eat_every_min else "Eat"
        items = "".join(f"<li><b>{n}</b> {e(name)}</li>" for n, name in card.eat_items)
        rows.append(_row("food", (
            f"<div>{head}</div>"
            f'<ul class="eat">{items}</ul>'
            f'<div class="sub">{card.target_carbs_g:.0f} g carbs · '
            f"{card.carbs_per_hour:.0f} g/h · sodium {card.sodium_mg_per_hour:.0f} mg/h</div>"
            f"{_flag(card.sodium_note)}"
        )))
    for cue in card.caffeine_cues:
        rows.append(_row("bolt", e(cue), cls="go-caf"))
    if not rows:
        return ""
    return (
        '<section class="go"><h2 class="sec">Eat and drink on this leg</h2>'
        f'{"".join(rows)}</section>'
    )


def _cond_html(card: MobileCard) -> str:
    """The light and the cold: the two things on a card that are not yours to
    decide. Last, because neither changes what you do at the table."""
    e = html.escape
    rows: list[str] = []
    if card.light_cue:
        rows.append(_row("moon", e(card.light_cue)))
    if card.weather_line:
        rows.append(_row("therm", (
            f"<div>{e(card.weather_line)}</div>"
            f"{_flag(card.weather_note)}{_flag(card.check_note)}"
        )))
    if not rows:
        return ""
    return f'<section class="cond"><h2 class="sec">Conditions</h2>{"".join(rows)}</section>'


def _piece_html(p: LegPiece, vmax: float) -> str:
    e = html.escape
    up = max(p.ascent_m, 0.0) / vmax * 100
    down = max(p.descent_m, 0.0) / vmax * 100
    meta = [] if p.grade_pct is None else [f"{abs(p.grade_pct):.0f}%"]
    meta.append(f"to {_whole(p.end_ele_m)} m")
    return (
        '<li class="pc">'
        f'<div class="pc-n">{p.index}</div>'
        '<div class="pc-main">'
        f'<div class="pc-head">{e(p.kind)} · {p.distance_km:.1f} km · ~{_dur(p.minutes)}</div>'
        f'<div class="vb"><span class="up">↑{_whole(p.ascent_m)} m</span>'
        f'<span class="trk"><i class="bu" style="width:{up:.0f}%"></i></span></div>'
        f'<div class="vb"><span class="dn">↓{_whole(p.descent_m)} m</span>'
        f'<span class="trk"><i class="bd" style="width:{down:.0f}%"></i></span></div>'
        f'<div class="pc-meta">{" · ".join(meta)}</div>'
        "</div></li>"
    )


def render_mobile_html(deck: MobileDeck) -> str:
    """Render a MobileDeck into a self-contained, offline-first, light-mode touch PWA."""
    e = html.escape
    manifest = {
        "name": deck.title,
        "short_name": deck.title[:12],
        "start_url": ".",
        "display": "standalone",
        "theme_color": "#ffffff",
        "background_color": "#ffffff",
    }
    manifest_uri = f"data:application/manifest+json,{urllib.parse.quote(json.dumps(manifest))}"
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", deck.title.lower()).strip("_")

    # One scale for every bar in the deck, so a long bar means the same
    # vertical on every card.
    vmax = max(
        (max(p.ascent_m, p.descent_m) for c in deck.cards for p in c.pieces),
        default=0.0,
    )
    vmax = vmax if vmax > 0 else 1.0

    cards: list[str] = []
    segs: list[str] = []
    for idx, card in enumerate(deck.cards):
        segs.append(
            f'<button type="button" class="leg-seg" data-leg-index="{idx}" '
            f'aria-label="Leg {card.leg_index}, to {e(card.end_name)}">{card.leg_index}</button>'
        )
        pieces = "".join(_piece_html(p, vmax) for p in card.pieces)
        cards.append(
            f'<article class="mobile-card" data-index="{idx}" '
            f'aria-label="Leg {card.leg_index}: {e(card.start_name)} to {e(card.end_name)}">'
            f"{_bound(_hero_html(card))}"
            f'<section class="prof"><h2 class="sec">Profile</h2>{card.svg_course}{card.svg_profile}</section>'
            f"{_bound(_go_html(card))}"
            '<section class="pieces"><h2 class="sec">Piece by piece</h2>'
            f'<ol class="pc-list">{_bound(pieces)}</ol></section>'
            f"{_bound(_cond_html(card))}"
            "</article>"
        )

    total = len(deck.cards)
    script = _JS.replace("__TOTAL__", str(total)).replace("__SLUG__", slug)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, '
        'user-scalable=no, viewport-fit=cover">\n'
        '<meta name="theme-color" content="#ffffff">\n'
        f"<title>{e(deck.title)} · Cue cards</title>\n"
        f'<link rel="manifest" href="{manifest_uri}">\n'
        f"<style>{_CSS}</style>\n</head>\n<body>\n"
        f'<svg class="sprite" aria-hidden="true">{_ICONS}<defs>{deck.course_defs}</defs></svg>\n'
        '<div id="app">\n'
        '<header class="top">'
        f'<button type="button" id="prev-btn" class="nav-btn" aria-label="Previous leg">{_icon("chev-l")}</button>'
        f'<span id="leg-badge" class="leg-badge">Leg 1 of {total}</span>'
        '<button type="button" id="wake-btn" class="wake-btn" aria-pressed="false">'
        'Keep awake: <span id="wake-state">off</span></button>'
        f'<button type="button" id="next-btn" class="nav-btn" aria-label="Next leg">{_icon("chev-r")}</button>'
        "</header>\n"
        f'<main id="viewport" class="card-viewport"><div id="deck-track" class="deck-track">{"".join(cards)}</div></main>\n'
        f'<nav class="leg-bar" aria-label="Legs">{"".join(segs)}</nav>\n'
        "</div>\n"
        f"<script>{script}</script>\n"
        "</body>\n</html>"
    )
