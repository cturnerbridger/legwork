"""Assemble the standalone HTML report.

One file, no network: the Plotly bundle, every figure and both colour modes
are embedded. Each figure is serialised twice, once per palette, because dark
mode is a selected rendering rather than a filter over the light one.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from html import escape
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from . import charts, theme
from .aidstations import CREW, FOOD, GATE, Leg, Station
from .climbs import Climb
from .conditions import CourseWeather, HourWeather
from .crosscheck import (DARK_TOLERANCE_C, DAY_TOLERANCE_C, CrossCheck,
                         models_url_for, which_way)
from .gear import HAND, PACK, WORN, GearList, pack_weight_g
from .grid import STATION_CARBS_CHOICES, LegGrid
from .grid import payload as grid_payload
from .nutrition import CIRCADIAN_LOW, FuelPlan, FuelTargets, LegFuel, Product
from .pacing import MEASURED_SLOWDOWN, Plan
from .results import Field
from .route import Route
from .solar import dark_fraction
from .thermal import WIND_CHILL_MAX_C, WIND_CHILL_MIN_KMH

#: Header labels the retune script matches to find the columns it rewrites.
#: Declared here, beside the table that emits them, so a renamed column is a
#: failing test rather than a slider that moves and changes nothing. The script
#: matches on a prefix, so no two labels may start alike.
LIVE_COLUMNS = {
    "target": "Target",
    "carried": "Carried",
    "miss": "Miss",
    "rate": "Carbs/h",
    "sodium": "Sodium",
    "fluid": "Fluid",
    "caffeine": "Caffeine",
    "weight": "Weight",
    "allocation": "What to carry",
}

#: What each dial is called and what it is for. `grid.payload` supplies the
#: numbers; the words are the document's, so they live here.
DIAL_COPY = {
    "station_carbs_g": (
        "Station food", "g per stop",
        "Food you expect to eat at each station: pasta, soup, whatever "
        "is out. It counts toward the leg that starts there, so leg 1 gets "
        "none. Nobody has seen this year's tables, so the default is zero and "
        "anything more is a bet. Sets every leg you have not set by hand."),
    "drink_mix_per_leg": (
        "Drink mix", "sachets per leg",
        "The most sachets on any leg you have not set by hand. Each needs "
        "about 500 ml of water and the vest holds a litre, so this is really "
        "a water limit. It also stops the solver packing only the densest "
        "thing on the shelf."),
    "fluid_ml_per_hour": (
        "Fluid", "ml per hour",
        "What you drink, not what you carry. You refill at almost every "
        "station, so it adds no weight and changes no food. It decides "
        "whether your sachets get enough water to dissolve in."),
}

#: A segment at or above this dark fraction is a torch hour outright.
TORCH_FULL = 0.9

#: Below this it is daylight for practical purposes.
TORCH_NONE = 0.05


def _coords(lat: float, lon: float) -> str:
    """Format latitude and longitude with hemisphere letters."""
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return "{:.3f}&deg;{}, {:.3f}&deg;{}".format(abs(lat), ns, abs(lon), ew)


def _ordinal(n: int) -> str:
    """1 -> 1st. The teens are the case every implementation forgets."""
    if 10 <= n % 100 <= 20:
        return "{}th".format(n)
    return "{}{}".format(n, {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"))


def _hms(seconds: float) -> str:
    total = int(round(seconds))
    return "{:d}:{:02d}:{:02d}".format(
        total // 3600, total % 3600 // 60, total % 60
    )


def _hm(seconds: float) -> str:
    """A duration to the minute, the way you would say it: 2h 05m."""
    total = int(round(seconds / 60))
    return "{:d}h {:02d}m".format(total // 60, total % 60)


def _leg_size(leg: Leg) -> str:
    """How long, how far and how much up: what a leg's fuel has to cover."""
    return "{} &middot; {:.1f} km &middot; +{:,.0f} m".format(
        _hm(leg.end_seconds - leg.start_seconds), leg.distance_km, leg.ascent)


def _deg(value: float) -> str:
    """Whole degrees with a true minus sign, or a dash where unknown."""
    if math.isnan(value):
        return "&ndash;"
    n = int(round(value))
    return ("&minus;" if n < 0 else "") + str(abs(n))


def _temp(value: float) -> str:
    text = _deg(value)
    return text if text == "&ndash;" else text + " &deg;C"


def _weather_cells(h: HourWeather) -> dict[str, str]:
    """One hour's weather as table text. Formatting only: the numbers were
    measured in `conditions.py`."""
    lo, hi = _deg(h.air_min_c), _deg(h.air_max_c)
    if lo == "&ndash;":
        air = lo
    elif lo == hi:
        air = lo + " &deg;C"
    else:
        air = lo + " to " + hi + " &deg;C"
    wind = ("&ndash;" if math.isnan(h.wind_kt)
            else "{:.0f} ({:.0f}) kt {}".format(h.wind_kt, h.gust_kt, h.heading))
    freezing = ("&ndash;" if math.isnan(h.freezing_m)
                else "{:,.0f} m".format(round(h.freezing_m, -2))
                + (" above" if h.above else ""))
    return dict(air=air, feels=_temp(h.feels_min_c), wind=wind,
                freezing=freezing)


def pacing_rows(
    plan: Plan,
    dark: list[tuple[dt.datetime, dt.datetime]],
    weather: CourseWeather | None = None,
) -> list[dict]:
    """The pacing table as data, so the HTML builder does no arithmetic.

    With `weather`, each row also carries `air`, `feels`, `wind` and
    `freezing`, already formatted.
    """
    hours = (weather.hours if weather is not None
             else (None,) * len(plan.segments))
    rows = []
    for seg, hour in zip(plan.segments, hours):
        frac = dark_fraction(seg.start_clock, seg.end_clock, dark)
        if frac >= TORCH_FULL:
            torch = "yes"
        elif frac > TORCH_NONE:
            torch = "part"
        else:
            torch = "no"
        rows.append(
            dict(
                index=seg.index,
                start=seg.start_clock.strftime("%a %H:%M"),
                end=seg.end_clock.strftime("%a %H:%M"),
                span="{:.1f} - {:.1f}".format(seg.start_km, seg.end_km),
                km=seg.distance_km,
                ascent=seg.ascent,
                descent=seg.descent,
                terrain=seg.terrain,
                kmh=seg.avg_pace_kmh,
                torch=torch,
            )
        )
        if hour is not None:
            rows[-1].update(_weather_cells(hour))
    return rows


def _table_html(rows: list[dict]) -> str:
    weather = "air" in rows[0]
    head = (
        "<tr><th>Hour</th><th>From</th><th>To</th><th>km</th>"
        "<th class=n>Distance</th><th class=n>D+</th><th class=n>D&minus;</th>"
        "<th>Terrain</th><th>Torch</th>"
        + ("<th class=n>Air</th><th class=n>Feels</th><th>Wind</th>"
           "<th class=n>0&deg;C line</th>" if weather else "")
        + "</tr>"
    )
    body = []
    for r in rows:
        body.append(
            '<tr class="torch-{torch}">'
            "<td class=hr>{index}</td><td>{start}</td><td>{end}</td>"
            "<td class=mono>{span}</td>"
            "<td class=n>{km:.1f} km</td><td class=n>{ascent:,.0f} m</td>"
            "<td class=n>{descent:,.0f} m</td><td>{terrain}</td>"
            "<td><span class=dot></span>{torch}</td>".format(**r)
            + ("<td class=n>{air}</td><td class=n>{feels}</td>"
               "<td>{wind}</td><td class=n>{freezing}</td>".format(**r)
               if weather else "")
            + "</tr>"
        )
    total = (
        "<tr class=tot><td colspan=4>Whole race</td>"
        "<td class=n>{:.1f} km</td><td class=n>{:,.0f} m</td>"
        "<td class=n>{:,.0f} m</td><td colspan={}></td></tr>".format(
            sum(r["km"] for r in rows),
            sum(r["ascent"] for r in rows),
            sum(r["descent"] for r in rows),
            6 if weather else 2,
        )
    )
    return (
        "<div class=scroll><table><thead>" + head + "</thead><tbody>"
        + "".join(body) + total + "</tbody></table></div>"
    )


def _climb_table_html(climbs: list[Climb], plan: Plan) -> str:
    if not climbs:
        return "<p class=note>No sustained climbs or descents of 150 m or more on this course.</p>"
    body = []
    for c in climbs:
        touched = c.hours_touched(plan.segments)
        hours = (
            str(touched[0]) if len(touched) == 1
            else "{}-{}".format(touched[0], touched[-1])
        )
        body.append(
            "<tr><td>{}</td><td class=mono>{:.1f} - {:.1f}</td>"
            "<td class=n>{:.1f} km</td><td class=n>{:+,.0f} m</td>"
            "<td class=n>{:+.1f}%</td><td class=n>{}</td></tr>".format(
                "Climb" if c.is_climb else "Descent",
                c.start_km, c.end_km, c.length_km,
                c.gain if c.is_climb else -c.gain,
                c.avg_gradient * 100, hours,
            )
        )
    return (
        "<div class=scroll><table><thead><tr><th>Feature</th><th>km</th>"
        "<th class=n>Length</th><th class=n>Vertical</th>"
        "<th class=n>Average</th><th class=n>Hour</th></tr></thead><tbody>"
        + "".join(body) + "</tbody></table></div>"
    )


def _advertised_note(smoothed: float, raw: float, advertised: float) -> str:
    """How the advertised ascent figure sits against the two measured ones.

    Computed rather than written down: on the previous course file 6,050 m fell
    neatly between the smoothed and raw totals, and on this one it is above
    both. A sentence asserting the old relationship would now be wrong, and
    would go on being wrong every time the GPX is replaced.
    """
    lo, hi = min(smoothed, raw), max(smoothed, raw)
    if lo <= advertised <= hi:
        return "which falls between the two"
    if advertised > hi:
        return (
            "which is above both &mdash; by {:,.0f} m on the smoothed figure "
            "and {:,.0f} m on the raw one".format(
                advertised - smoothed, advertised - raw)
        )
    return (
        "which is below both &mdash; by {:,.0f} m on the smoothed figure and "
        "{:,.0f} m on the raw one".format(
            smoothed - advertised, raw - advertised)
    )


def _product_table_html(products: list[Product]) -> str:
    """The shelf, per unit as sold. Sodium twice: mg, and as salt."""
    body = []
    for p in products:
        body.append(
            "<tr><td>{}</td><td class=mono>{}</td><td class=n>{:.0f} g</td>"
            "<td class=n>{:.0f}</td><td class=n>{:.0f} g</td>"
            "<td class=n>{:.2f}</td><td class=n>{:,.0f} mg</td>"
            "<td class=n>{:.2f} g</td><td class=n>{}</td></tr>".format(
                escape(p.name), p.category.replace("_", " "), p.unit_g, p.kcal,
                p.carbs_g, p.carb_density, p.sodium_mg, p.salt_g,
                "{:.0f} mg".format(p.caffeine_mg) if p.has_caffeine
                else "&mdash;",
            )
        )
    return (
        "<div class=scroll><table><thead><tr><th>Product</th>"
        "<th>Category</th><th class=n>Unit</th><th class=n>kcal</th>"
        "<th class=n>Carbs</th><th class=n>Carbs per g</th>"
        "<th class=n>Sodium</th><th class=n>As salt</th>"
        "<th class=n>Caffeine</th></tr></thead><tbody>"
        + "".join(body) + "</tbody></table></div>"
    )


def _station_table_html(stations: list[Station]) -> str:
    """Every waypoint the course file carries, in the order you meet them."""
    body = []
    for st in stations:
        caps = escape(", ".join(sorted(c for c in st.capabilities if c != GATE)))
        body.append(
            "<tr><td class=mono>{:.1f}</td><td>{}</td>"
            "<td class=n>{:,.0f} m</td><td>{}</td><td>{}</td>"
            "<td>{}</td></tr>".format(
                st.km, escape(st.name), st.ele,
                st.eta.strftime("%a %H:%M") if st.eta else "&mdash;",
                st.gate.strftime("%a %H:%M") if st.gate else "&mdash;",
                caps or "&mdash;",
            )
        )
    return (
        "<div class=scroll><table><thead><tr><th class=n>km</th>"
        "<th>Station</th><th class=n>Elevation</th><th>ETA</th>"
        "<th>Cut-off</th><th>Available</th></tr></thead><tbody>"
        + "".join(body) + "</tbody></table></div>"
    )


def _leg_table_html(legs: list[Leg]) -> str:
    """The legs as geometry: what you have to cross between refills."""
    body = []
    for leg in legs:
        body.append(
            "<tr><td class=hr>{}</td><td>{}</td><td>{}</td>"
            "<td class=mono>{:.1f} - {:.1f}</td><td class=n>{:.1f} km</td>"
            "<td class=n>{}</td><td class=n>{:,.0f} m</td>"
            "<td class=n>{:,.0f} m</td><td>{}</td>"
            "<td class=n>{:.0f}%</td></tr>".format(
                leg.index, escape(leg.start_name), escape(leg.end_name),
                leg.start_km, leg.end_km, leg.distance_km,
                _hms(leg.end_seconds - leg.start_seconds),
                leg.ascent, leg.descent, leg.terrain,
                leg.dark_fraction * 100,
            )
        )
    total = (
        "<tr class=tot><td colspan=4>All legs</td><td class=n>{:.1f} km</td>"
        "<td class=n>{}</td><td class=n>{:,.0f} m</td>"
        "<td class=n>{:,.0f} m</td><td colspan=2></td></tr>".format(
            sum(leg.distance_km for leg in legs),
            _hms(sum(leg.end_seconds - leg.start_seconds for leg in legs)),
            sum(leg.ascent for leg in legs),
            sum(leg.descent for leg in legs),
        )
    )
    return (
        "<div class=scroll><table><thead><tr><th>Leg</th><th>From</th>"
        "<th>To</th><th class=n>km</th><th class=n>Distance</th>"
        "<th class=n>Time</th><th class=n>D+</th><th class=n>D&minus;</th>"
        "<th>Terrain</th><th class=n>Dark</th></tr></thead><tbody>"
        + "".join(body) + total + "</tbody></table></div>"
    )


def _allocation(items: list[tuple[Product, int]]) -> str:
    return ", ".join(
        "{} &times; {}".format(n, escape(product.name)) for product, n in items
    ) or "&mdash;"


def _stepper(act: str, leg: int, value: str, label: str, k: int = -1) -> str:
    """One minus, value, plus control in the fuel table.

    Python writes the plan's value so the table reads correctly before the
    script runs; the page rewrites it on every retune and disables a button
    with nowhere to go. `k` is a shelf position for a nudge and -1 otherwise.
    """
    return (
        "<span class=step data-act={act} data-leg={leg} data-k={k}>"
        "<button type=button data-d=-1 aria-label=\"{label}, down\">"
        "&minus;</button><b>{value}</b>"
        "<button type=button data-d=1 aria-label=\"{label}, up\">+</button>"
        "</span>"
    ).format(act=act, leg=leg, k=k, value=value, label=escape(label))


def _leg_credit(lf: LegFuel, targets: FuelTargets) -> float | None:
    """The credit dial this leg sits at, or None for a leg with no station.

    The dial's position, not `station_credit_g`: the credit is clamped to what
    the leg needs, and the page shows where the dial is, exactly as its
    `legPosition` does.
    """
    if lf.leg.start_station is None:
        return None
    if lf.override.station_carbs_g is not None:
        return lf.override.station_carbs_g
    return targets.station_carbs_g


def _leg_mix(lf: LegFuel) -> int:
    """Drink-mix units carried on this leg -- what the Drink mix stepper steps."""
    return sum(n for p, n in zip(lf.products, lf.counts) if p.is_drink_mix)


def _leg_marks(lf: LegFuel) -> str:
    """What the runner changed on this leg, in words, or "".

    A marker is words and never a colour: colour follows the entity, and a
    hand-set leg is the same leg.
    """
    words = []
    if lf.override.pinned:
        words.append("set by hand")
    if lf.nudge_words:
        words.append(escape(lf.nudge_words))
    return "; ".join(words)


def _fuel_table_html(fuel: FuelPlan, live: bool = False) -> str:
    """What the solver chose for each leg, and what it came to.

    `live` adds the controls: a credit and a sachet stepper on every leg, an
    edit button that opens a stepper per product, a reset button, and the words
    that say a leg was set by hand. Without it the table is the plan as numbers,
    in the same thirteen columns.
    """
    t = fuel.targets
    band = t.sodium_band
    running_caffeine = 0.0
    total_credit = 0.0
    body = []
    for n, lf in enumerate(fuel.legs):
        idx = lf.leg.index
        running_caffeine += lf.caffeine_mg
        credit = _leg_credit(lf, t)
        mix = _leg_mix(lf)
        total_credit += credit or 0.0
        flag = lf.sodium_flag(band)
        sodium = "{:,.0f}".format(lf.sodium_mg_per_hour)
        if flag:
            sodium += " <span class=warn>{}</span>".format(flag)
        fluid = "{:,.0f} ml".format(lf.fluid_ml)
        if lf.ml_per_mix_unit is not None:
            fluid += " <small>{:,.0f}/mix</small>".format(lf.ml_per_mix_unit)
        if lf.concentration_flag:
            fluid += " <span class=warn>{}</span>".format(
                lf.concentration_flag)
        caffeine = (
            "{:.0f} of {:.0f} mg".format(lf.caffeine_mg, running_caffeine)
            if lf.caffeine_mg else "&mdash;"
        )
        if lf.caffeine_flag:
            caffeine += " <span class=warn>{}</span>".format(lf.caffeine_flag)
        credit_text = "&mdash;" if credit is None else "{:.0f} g".format(credit)
        # Rows are named by the station a leg ends at; a credit is eaten at the
        # one it starts at. Without the name, 80 g on leg 3 is a puzzle about
        # which table the pasta is on.
        at = ("" if credit is None else
              "<small class=at>at {}</small>".format(escape(lf.leg.start_name)))
        mix_text = str(mix)
        marks = _leg_marks(lf)
        to = escape(lf.leg.end_name)
        if live:
            if credit is not None:
                credit_text = _stepper(
                    "credit", idx, "{:.0f} g".format(credit),
                    "Leg {} station credit".format(idx))
            mix_text = _stepper(
                "mix", idx, str(mix), "Leg {} drink mix".format(idx))
            to += (
                " <button type=button class=open aria-expanded=false "
                "aria-controls=fuel-sub-{i}>edit</button>"
                "<button type=button class=reset{hidden}>reset</button>"
            ).format(i=idx, hidden="" if marks else " hidden")
        to += "<small class=size>{}</small>".format(_leg_size(lf.leg))
        to += "<small class=mark>{}</small>".format(marks)
        body.append(
            "<tr class=\"{}\" data-leg={}><td class=hr>{}</td><td>{}</td>"
            "<td class=\"n dialcol\">{}</td><td class=\"n dialcol\">{}</td>"
            "<td class=n>{:.0f} g</td>"
            "<td class=n>{:.0f} g</td><td class=n>{:+.1f} g</td>"
            "<td class=n>{:.0f}</td><td class=n>{}</td>"
            "<td class=n>{}</td>"
            "<td class=n>{}</td><td class=n>{:,.0f} g</td>"
            "<td>{}</td></tr>".format(
                "leg alt" if live and n % 2 else "leg", idx, idx, to,
                credit_text + at, mix_text,
                lf.target_carbs, lf.carbs, lf.miss, lf.carbs_per_hour,
                sodium, fluid, caffeine, lf.weight_g, _allocation(lf.items),
            )
        )
        if live:
            folded = ""
            if credit is not None:
                folded += "<span class=fold>Credit at {} {}</span>".format(
                    escape(lf.leg.start_name),
                    _stepper("credit", idx, "{:.0f} g".format(credit),
                             "Leg {} station credit".format(idx)))
            folded += "<span class=fold>Drink mix {}</span>".format(
                _stepper("mix", idx, str(mix),
                         "Leg {} drink mix".format(idx)))
            nudges = "".join(
                "<span>{} {}</span>".format(
                    escape(p.name),
                    _stepper("nudge", idx, str(lf.counts[k]),
                             "Leg {} {}".format(idx, p.name), k),
                )
                for k, p in enumerate(fuel.products) if not p.is_drink_mix
            )
            body.append(
                "<tr class=\"{}\" data-leg={} id=fuel-sub-{} hidden>"
                "<td colspan=13><div class=nudges>{}{}</div></td></tr>".format(
                    "sub alt" if n % 2 else "sub", idx, idx, folded, nudges)
            )
    cap = fuel.caffeine_cap_flag()
    total = (
        "<tr class=tot><td colspan=2>Whole race</td>"
        "<td class=\"n dialcol\">{:,.0f} g</td>"
        "<td class=\"n dialcol\">{}</td>"
        "<td class=n>{:,.0f} g</td>"
        "<td class=n>{:,.0f} g</td><td class=n>{:+.1f} g</td>"
        "<td class=n>{:.0f}</td><td class=n>{:,.0f}</td>"
        "<td class=n>{:,.0f} ml</td>"
        "<td class=n>{}</td><td class=n>{:,.0f} g</td>"
        "<td>{:,.0f} kcal, {} units</td></tr>".format(
            total_credit, sum(_leg_mix(lf) for lf in fuel.legs),
            fuel.total_target_carbs, fuel.total_carbs,
            fuel.total_carbs - fuel.total_target_carbs,
            fuel.total_carbs / fuel.hours if fuel.hours else 0.0,
            fuel.mean_sodium_mg_per_hour, fuel.total_fluid_ml,
            "<span class=warn>{}</span>".format(cap) if cap
            else "{:.0f} mg".format(fuel.total_caffeine_mg),
            fuel.total_weight_g, fuel.total_kcal, fuel.total_units,
        )
    )
    return (
        "<div class=scroll><table id=fuel-table{}><thead><tr>"
        "<th>Leg</th><th>To</th><th class=n>Credit</th><th class=n>Drink mix</th>"
        "<th class=n>Target</th><th class=n>Carried</th><th class=n>Miss</th>"
        "<th class=n>Carbs/h</th><th class=n>Sodium mg/h</th>"
        "<th class=n>Fluid</th><th class=n>Caffeine</th><th class=n>Weight</th>"
        "<th>What to carry</th></tr></thead><tbody>".format(
            " class=live" if live else "")
        + "".join(body) + total + "</tbody></table></div>"
    )


def _carry_table_html(fuel: FuelPlan) -> str:
    """One row per drop bag: where it is handed over and what is in it."""
    body = []
    for i, load in enumerate(fuel.carry, start=1):
        covered = ", ".join(str(n) for n in load.covers) or "&mdash;"
        body.append(
            "<tr><td class=hr>{}</td><td>{}</td>"
            "<td class=mono>{:.1f} - {:.1f}</td><td class=n>{}</td>"
            "<td class=n>{}</td><td class=n>{:.0f} g</td>"
            "<td class=n>{:,.0f} g</td><td>{}</td></tr>".format(
                i, escape(load.leg.start_name), load.leg.start_km, load.leg.end_km,
                covered, load.units, load.carbs, load.weight_g,
                _allocation(load.items),
            )
        )
    total = (
        "<tr class=tot><td colspan=4>All bags</td><td class=n>{}</td>"
        "<td class=n>{:,.0f} g</td><td class=n>{:,.0f} g</td>"
        "<td></td></tr>".format(
            sum(load.units for load in fuel.carry),
            sum(load.carbs for load in fuel.carry),
            sum(load.weight_g for load in fuel.carry),
        )
    )
    return (
        "<div class=scroll><table><thead><tr><th>Bag</th>"
        "<th>Leave with it from</th><th class=n>Covers km</th>"
        "<th class=n>Legs</th><th class=n>Units</th><th class=n>Carbs</th>"
        "<th class=n>Weight</th><th>Contents</th></tr></thead><tbody>"
        + "".join(body) + total + "</tbody></table></div>"
    )


def _start_line_table_html(fuel: FuelPlan) -> str:
    """The single carried load, broken out by product rather than by bag.

    With no handover anywhere there is one load, so a per-bag table would be one
    row under a total. Per product is the breakdown that answers the question
    the number raises: what is the 2.6 kg made of?
    """
    load = fuel.carry[0]
    body = []
    for product, n in load.items:
        body.append(
            "<tr><td class=hr>{}</td><td>{}</td><td class=n>{}</td>"
            "<td class=n>{:.0f} g</td><td class=n>{:,.0f} g</td>"
            "<td class=n>{:,.0f}</td></tr>".format(
                escape(product.name), product.category.replace("_", " "), n,
                product.carbs_g * n, product.unit_g * n, product.kcal * n,
            )
        )
    total = (
        "<tr class=tot><td colspan=2>Everything</td><td class=n>{}</td>"
        "<td class=n>{:,.0f} g</td><td class=n>{:,.0f} g</td>"
        "<td class=n>{:,.0f}</td></tr>".format(
            load.units, load.carbs, load.weight_g, fuel.total_kcal,
        )
    )
    return (
        "<div class=scroll><table><thead><tr><th>Product</th>"
        "<th>Category</th><th class=n>Units</th><th class=n>Carbs</th>"
        "<th class=n>Weight</th><th class=n>kcal</th></tr></thead><tbody>"
        + "".join(body) + total + "</tbody></table></div>"
    )


def _spike_table_html(fuel: FuelPlan) -> str:
    """One row per spike: when to take it, what for, and where you will be."""
    body = []
    for spike in fuel.spikes:
        body.append(
            "<tr><td class=hr>{}</td><td class=mono>{}</td>"
            "<td class=mono>{}</td><td class=n>{}</td><td class=n>{:.0f} mg</td>"
            "<td class=n>{}</td></tr>".format(
                spike.name.capitalize(),
                spike.swallow.strftime("%a %H:%M"),
                spike.target.strftime("%a %H:%M"),
                spike.units, spike.mg,
                spike.leg_index or "&mdash;",
            )
        )
    total = (
        "<tr class=tot><td colspan=3>The race</td><td class=n>{}</td>"
        "<td class=n>{:.0f} mg</td><td class=n></td></tr>".format(
            sum(s.units for s in fuel.spikes), fuel.total_caffeine_mg,
        )
    )
    return (
        "<div class=scroll><table><thead><tr><th>Spike</th>"
        "<th>Swallow at</th><th>Peaks at</th><th class=n>Units</th>"
        "<th class=n>Caffeine</th><th class=n>Leg</th></tr></thead><tbody>"
        + "".join(body) + total + "</tbody></table></div>"
    )


def _gear_table_html(gear: GearList, live: bool = False) -> str:
    """The kit list, grouped by where it is, with a total per group.

    Grouped rather than sorted by weight: the runner wrote this list and the
    question it answers is "what is in the pack", not "what is heaviest". A
    group with nothing in it is omitted rather than shown empty.

    With `live`, every optional item *in the pack* gets a checkbox, because the
    pack is the only place something can be taken out of: unticking the poles
    would move a number they are not in. Mandatory items get none -- a checkbox
    that cannot be unticked is a lie about the choice you have.
    """
    headings = ((PACK, "In the pack"), (WORN, "Worn"), (HAND, "In hand"))
    body = []
    for place, heading in headings:
        items = gear.group(place)
        if not items:
            continue
        body.append(
            "<tr class=tot><td colspan=2>{}</td><td class=n>{:,.0f} g</td>"
            "</tr>".format(heading, gear.weight_g(place))
        )
        for item in items:
            arguable = "mandatory" if item.mandatory else "optional"
            if live and not item.mandatory and item.carried == PACK:
                arguable = (
                    '<label><input type=checkbox class=gearbox value="{}"> '
                    "leave it behind</label>".format(escape(item.name))
                )
            body.append(
                "<tr><td class=hr>{}</td><td class=mono>{}</td>"
                "<td class=n>{:,.0f} g</td></tr>".format(
                    escape(item.name), arguable, item.grams,
                )
            )
    body.append(
        "<tr class=tot><td>Everything on the list</td>"
        "<td class=mono>{:,.0f} g of it optional</td>"
        "<td class=n>{:,.0f} g</td></tr>".format(gear.optional_g, gear.total_g)
    )
    return (
        "<div class=scroll><table><thead><tr><th>Item</th><th>Arguable?</th>"
        "<th class=n>Weight</th></tr></thead><tbody>"
        + "".join(body) + "</tbody></table></div>"
    )


def _retune_payload(
    fuel: FuelPlan, grid: tuple[LegGrid, ...], gear: GearList | None
) -> dict:
    """The grid's numbers, plus the words and the two things it cannot know."""
    data = grid_payload(grid, fuel)
    for dial in data["dials"]:
        label, unit, note = DIAL_COPY[dial["key"]]
        dial["label"], dial["unit"], dial["note"] = label, unit, note
    data["columns"] = dict(LIVE_COLUMNS)
    data["gear"] = {
        "pack_g": gear.pack_g if gear is not None else 0.0,
        "optional": {
            item.name: item.grams
            for item in (gear or ())
            if not item.mandatory and item.carried == PACK
        },
        # The whole list in file order, for the packing CSV.
        "items": [
            {"name": item.name, "grams": item.grams, "carried": item.carried,
             "mandatory": item.mandatory}
            for item in (gear or ())
        ],
    }
    return data


def _dial_html(dial: dict) -> str:
    """One slider, indexed rather than valued.

    The slider's own value is a position in `values`, not a quantity. That is
    what lets an uneven set of ticks -- an off-grid `--station-carbs` adds one --
    still move a step at a time.
    """
    rest = dial["values"].index(dial["rest"])
    return (
        "<div class=dial><label for=dial-{key}>{label}</label>"
        "<output id=out-{key}>{value:g} {unit}</output>"
        "<input type=range id=dial-{key} min=0 max={top} step=1 value={rest}>"
        "<small>{note}</small></div>"
    ).format(
        key=dial["key"], label=dial["label"], unit=dial["unit"],
        value=dial["rest"], top=len(dial["values"]) - 1, rest=rest,
        note=dial["note"],
    )


def _retune_card(
    fuel: FuelPlan, grid: tuple[LegGrid, ...], gear: GearList | None
) -> str:
    """Three dials, a live total, and a button that writes the position down."""
    data = _retune_payload(fuel, grid, gear)
    dials = "".join(_dial_html(d) for d in data["dials"])
    pack = (
        "<tr><td>On your back at km 0</td><td class=n id=s-pack></td></tr>"
        if gear is not None else ""
    )
    return (
        "<section class=card><h2>Retune it</h2>"
        "<p class=lede>Change how much you expect to eat at each station, how "
        "many drink-mix sachets you carry per leg, and how much you drink. "
        "The fuel table below follows. You can also set any single leg in "
        "that table. All {} combinations were solved when the report was "
        "built, so the page just looks them up.</p>".format(
            sum(len(g.counts) for g in grid))
        + "<div class=dials>" + dials + "</div>"
        "<p class=note><button type=button id=reset-all>Reset every leg"
        "</button> Put every leg you changed by hand back on these dials.</p>"
        + "<div class=scroll><table><tbody>"
        "<tr><td>Carbohydrate</td><td class=n id=s-carbs></td></tr>"
        "<tr><td>Against a target of</td><td class=n id=s-target></td></tr>"
        "<tr><td>Units to buy</td><td class=n id=s-units></td></tr>"
        "<tr><td>Food weight</td><td class=n id=s-weight></td></tr>"
        "<tr><td>Energy</td><td class=n id=s-kcal></td></tr>"
        "<tr><td>Caffeine</td><td class=n id=s-caffeine></td></tr>"
        "<tr><td>Fluid</td><td class=n id=s-fluid></td></tr>"
        + pack
        + "</tbody></table></div>"
        "<p class=note>"
        "<button type=button id=apply hidden>Apply to race cards</button>"
        "<button type=button id=save>Save checkpoint.csv</button>"
        "<button type=button id=packing>Download packing list</button>"
        "<span id=apply-status role=status></span></p>"
        "<p class=note id=apply-how>To put these choices on the race cards, "
        "save the checkpoint next to the course file and rebuild: "
        "<code>legwork --checkpoint checkpoint.csv</code>. "
        "Or run <code>legwork serve</code> and use the "
        "<b>Apply to race cards</b> button that appears here.</p>"
        "<p class=note>The packing list is one CSV: everything that goes in "
        "the pack (there are no drop bags), then what to eat on each leg.</p>"
        "</section>"
    )


def _fuel_method(
    fuel: FuelPlan | None,
    stations: list[Station] | None = None,
    positions: int = 0,
) -> str:
    """The fuelling assumptions, in the method card idiom.

    Everything here is a choice rather than a measurement, which is why so many
    of these carry the flag rule. The solver is exact; the inputs are opinions.
    """
    if fuel is None:
        return ""

    t = fuel.targets
    flagged = fuel.flagged_legs
    mixes = [p for p in fuel.products if p.is_drink_mix]
    mix_ml = mixes[0].ml_per_unit if mixes else 0.0

    retune_dt = (
        (
            "<dt class=flag>The page adds up; it never solves.</dt>"
            "<dd>All {} per-leg options were solved by the same code that "
            "made the plan, and the page stores only the unit counts. "
            "Everything it shows &mdash; grams, carbs, calories, sodium, "
            "caffeine, millilitres &mdash; is <b>linear in the counts</b>, so "
            "the browser's sums are exact. Nothing is fetched or re-optimised, "
            "and the judgement calls stay in one place: two solvers would "
            "sooner or later give two answers.</dd>"
        ).format(positions)
        if positions
        else ""
    )

    part1 = (
        "<dt class=flag>The carbohydrate target is a rate you picked.</dt>"
        "<dd>Each leg aims for {:.0f} g an hour of moving time. That is a "
        "trainable tolerance, not a law, and there is no gut in this model: it "
        "cannot tell you {:.0f} g/h is too much, only what it weighs. Hitting "
        "it also takes time to eat, which the pacing leaves out.</dd>"

        "<dt>The allocation is exact, so the cost function is the "
        "assumption.</dt>"
        "<dd>Whole units, every combination checked, so the answer is the true "
        "best for the costs as written. The judgement lives in those costs: "
        "{:.3f} g of carbohydrate error per gram carried, the caps, and the "
        "palatability terms. Change one and the plan changes.</dd>"

        "<dt class=flag>Palatability is priced by guess.</dt>"
        "<dd>Small penalties for gels on a climb, solids on a long descent, "
        "savoury food early, more than {} gels in a leg, or more than {} of "
        "any one product. Common sense, not evidence. The per-product cap was "
        "not in the design: without it, leg 1 came back as eight identical "
        "bars. Best fit on paper; nobody would eat it.</dd>"

        "<dt class=flag>Sodium is solved to a band, never to a number.</dt>"
        "<dd>The plan pays for any distance outside {:.0f} to {:.0f} mg/h and "
        "nothing for where it sits inside, so a leg that is already fine never "
        "gives up carbohydrate accuracy for sodium. Sweat sodium varies "
        "several-fold between people and there is no sweat rate or humidity "
        "here, so a band is as precise as the evidence allows. {} of the {} "
        "legs sit outside it.</dd>"

        "<dt class=flag>Crew access is not a drop bag.</dt>"
        "<dd>The course file marks {} stations as crew-accessible, and this "
        "report once turned that into five drop bags. That was wrong: "
        "<code>CREW</code> says where someone may stand, not that a bag will "
        "be waiting. Everything is carried from km 0 unless "
        "<code>--drop-bags</code> says otherwise.</dd>"

        "<dt class=flag>Fluid is reported, never prescribed.</dt>"
        "<dd>The plan assumes {:.0f} ml an hour, {:,.0f} ml for the race, "
        "against generic guidance of {:.0f} to {:.0f} ml an hour. A real "
        "answer needs a sweat rate and the humidity, and neither is here. What "
        "the number is good for is concentration: a sachet wants {:.0f} ml, "
        "and the table shows how much each one actually gets.</dd>"

        "<dt class=flag>Station food is a dial, not a constant.</dt>"
        "<dd>{:.0f} g per food station, taken off the leg that starts there. "
        "The race has not published its catering, so any figure is a guess "
        "&mdash; which is why it is a dial: you see what the bet is worth in "
        "grams. The default is zero.</dd>".format(
            t.carbs_per_hour, t.carbs_per_hour, t.weight_penalty,
            t.max_gels_per_leg, t.max_same_product_per_leg,
            t.sodium_band[0], t.sodium_band[1], len(flagged), len(fuel.legs),
            sum(1 for st in stations or [] if st.has(CREW)),
            t.fluid_ml_per_hour, fuel.total_fluid_ml,
            t.fluid_band[0], t.fluid_band[1], mix_ml,
            t.station_carbs_g,
        )
    )

    part2 = (
        "<dt class=flag>Caffeine is placed by the clock.</dt>"
        "<dd>Two doses, not a trickle: one as the light goes and one in the "
        "middle of the overnight low, each swallowed {:.0f} minutes early. "
        "{:.0f} mg asked for at each, rounded to whole units: {:.0f} mg in all "
        "against a {:.0f} mg ceiling. The lag, the dose and the timing are "
        "assumptions. What is not: a clock time still holds after you have "
        "stood at an aid station, and a position does not.</dd>"

        "<dt>Pack weight is food plus pack gear, and nothing else.</dt>"
        "<dd>Fluid is left out: you refill at almost every station, so you "
        "never carry race-scale water, and a litre folded in would inflate the "
        "number. Worn and in-hand items are shown but not added. The kit list "
        "is yours, and nothing checks it against the race rules.</dd>"

        "<dt>Time gates are shown, never checked.</dt>"
        "<dd>Cut-offs are printed as the course file gives them. Nothing "
        "compares them with an ETA, because the ETAs have no stops in them and "
        "the margin would look safer than it is.</dd>".format(
            t.caffeine_onset_min, t.caffeine_spike_mg,
            fuel.total_caffeine_mg, t.caffeine_cap_mg,
        )
    )

    return part1 + retune_dt + part2


def _tile(value: str, label: str, note: str = "") -> str:
    extra = "<small>" + note + "</small>" if note else ""
    return (
        "<div class=tile><b>" + value + "</b><span>" + label + "</span>"
        + extra + "</div>"
    )


def _card(div_id: str, title: str, lede: str, body: str = "") -> str:
    return (
        "<section class=card><h2>" + title + "</h2><p class=lede>" + lede
        + "</p><div class=plot id=" + div_id + "></div>" + body + "</section>"
    )


def _weather_lede(w: CourseWeather, check: CrossCheck | None = None,
                  models_url: str | None = None) -> str:
    """Where the forecast is from, when it was issued, and what was done to it.

    Everything taken from the file is escaped: it is text someone pasted.
    `check` is the forecast held against other models; without one that
    reaches the race, `models_url` is where to save one from.
    """
    f = w.forecast
    where = escape(f.name) if f.name else "the forecast point"
    if w.adjusted:
        text = (
            "The forecast for {} at {:,.0f} m, adjusted to your height along "
            "the course at {:.1f} &deg;C per km and read at the time you get "
            "there. The dotted line is the forecast as issued; the gap to the "
            "solid line is the height adjustment."
            .format(where, w.forecast_ele_m, w.lapse_c_per_km))
    else:
        text = (
            "The forecast for {}, <b>not adjusted for elevation</b>: nothing "
            "gave the forecast point's height, and a guessed one would be a "
            "number nobody measured.".format(where))
    text += " Feels-like is wind chill on the steady wind; hover for gusts."
    if f.updated:
        text += " Issued " + escape(f.updated) + "."
    if f.source_url:
        text += ' <a href="{}">Live forecast</a>.'.format(
            escape(f.source_url, quote=True))
    if w.coldest is None:
        text += " The forecast does not reach any hour of this plan."
    lead, tail = _check_words(check, models_url)
    return lead + text + tail


def _check_words(check: CrossCheck | None,
                 url: str | None) -> tuple[str, str]:
    """The forecast against other models, as a warning to lead the card with
    and a sentence to end it on. A disagreement leads, because every number
    after it is in doubt."""
    checked = check.checked if check is not None else ()
    if not checked:
        if url is None:
            return "", ""
        why = ("<b>Not checked against other models.</b>" if check is None
               else "<b>Not checked against other models:</b> the models "
                    "file does not reach the race.")
        return "", (
            " " + why + ' Save <a href="{}">their forecast for this point</a> '
            "as <code>open_meteo_forecast.json</code>, or name it with "
            "<code>--crosscheck</code>, the same day you paste this one, and "
            "build again.".format(escape(url, quote=True)))

    names = [escape(n) for n in check.models.names]
    n, k = len(check.readings), len(checked)
    held = "Held against {} and {} at ".format(", ".join(names[:-1]),
                                               names[-1])
    held += ("the {} readings the race reads".format(n) if k == n else
             "{} of the {} readings the race reads (the models do not reach "
             "the other {})".format(k, n, n - k))
    bad = check.disagreements
    if not bad:
        return "", (" " + held + ", it agrees at every one. That says the "
                    "paste is no stranger than another model would be, not "
                    "that it will be right.")
    w = max(bad, key=lambda r: r.gap_c)
    at = (" at {:,.0f} m".format(check.paste_ele_m)
          if check.paste_ele_m is not None else "")
    lo, hi = _deg(w.low_c), _deg(w.high_c)
    theirs = lo if lo == hi else lo + " to " + hi
    return (
        "<span class=warn>Other models disagree with this forecast.</span> "
        + held + ", it sits outside their range at {} by more than an "
        "independent forecast does one hour in a hundred: {:.1f} &deg;C in "
        "daylight, {:.1f} &deg;C after dark. Worst is {}{}: {} against their "
        "{} &deg;C. Compare the paste with the live forecast before trusting "
        "these numbers. ".format(
            len(bad), DAY_TOLERANCE_C, DARK_TOLERANCE_C,
            w.time.strftime("%a %H:%M"), at, _temp(w.paste_c), theirs),
        "")


def _coldest_note(c: HourWeather, check: CrossCheck | None = None) -> str:
    """Where and when the coldest point is, and whether other models doubt
    the readings it was read from."""
    note = "km {:.1f} &middot; {:,.0f} m &middot; {}".format(
        c.km, c.ele_m, c.clock.strftime("%a %H:%M"))
    doubt = (check.disagreements_between(c.clock, c.clock)
             if check is not None else ())
    if doubt:
        way = which_way(doubt)
        note += " &middot; <span class=warn>{}</span>".format(
            "other models read " + way if way else "other models disagree")
    return note


def _models_url(route: Route, plan: Plan, w: CourseWeather) -> str | None:
    """Where to save the models from: the paste's point, or the course's
    where it has none, at the height the paste is read at."""
    return models_url_for(w.forecast, plan.start_time, plan.finish_time,
                          lat=float(route.lat[0]), lon=float(route.lon[0]),
                          forecast_ele=w.forecast_ele_m)


def _check_footer(check: CrossCheck) -> str:
    """Where the models are for. A file saved for the wrong place is not
    detected, so its point is printed."""
    m = check.models
    where = (_coords(m.lat, m.lon)
             if m.lat is not None and m.lon is not None
             else "their own point")
    height = " at {:,.0f} m".format(m.ele_m) if m.ele_m is not None else ""
    return " Models for {}{}.".format(where, height)


def _weather_note(w: CourseWeather) -> str:
    """What the figure cannot know, in words."""
    if w.adjusted:
        parts = [
            "{:.1f} &deg;C per km is an assumption, not a measurement."
            .format(w.lapse_c_per_km),
            "On a still, clear night cold air sinks into the valleys, which "
            "this cannot show, so valley figures after dark are an upper "
            "bound: it may be colder.",
        ]
    else:
        parts = ["Add the height to the file's Location line, or pass "
                 "<code>--forecast-ele</code>, to carry it to the course."]
    parts += [
        "Wind is the forecast point's everywhere, not adjusted for "
        "exposure: ridges will be windier, forest calmer.",
        "Wind chill only applies at or below {:.0f} &deg;C and at or above "
        "{:.1f} km/h; otherwise feels-like is the air."
        .format(WIND_CHILL_MAX_C, WIND_CHILL_MIN_KMH),
        "There is no heat index: the forecast has no humidity.",
    ]
    if w.distance_km is not None:
        parts.append("The course is {:.1f} to {:.1f} km from the forecast "
                     "point.".format(*w.distance_km))
    return "<p class=note>" + " ".join(parts) + "</p>"


def _weather_footer(w: CourseWeather) -> str:
    f = w.forecast
    where = (_coords(f.lat, f.lon)
             if f.lat is not None and f.lon is not None else "its point")
    if not w.adjusted:
        return " Forecast for {}, not adjusted for elevation.".format(where)
    return (" Forecast for {} at {:,.0f} m, carried at {:.1f} &deg;C per km."
            .format(where, w.forecast_ele_m, w.lapse_c_per_km))


def _pace(kmh: float) -> str:
    """A speed as a pace, m:ss per km, rounded to the second."""
    m, s = divmod(int(round(3600.0 / kmh)), 60)
    return "{:d}:{:02d}".format(m, s)


def _fatigue_pct(plan: Plan) -> str:
    """The setting as the runner would type it: 27, not 27.0; 7.5 stays 7.5."""
    return "{:g}".format(plan.fatigue.slowdown * 100.0)


def _fatigue_note(plan: Plan) -> str:
    """What the plan card says about slowing down, with the paces it implies.

    Both paces are the calibrated flat speed times the curve's two ends, so
    they are this plan's, not a constant.
    """
    if plan.fatigue.slowdown == 0:
        return ("<p class=note>Fatigue is off: the same ground takes the same "
                "time all day.</p>")
    flat = plan.model.flat_kmh
    return (
        "<p class=note>You slow down on purpose: the same ground takes "
        "{pct}% longer at the finish than at the start, from {gun}/km on the "
        "flat to {end}/km. That puts more ground in the early hours without "
        "changing the total. {pct}% is a setting (<code>--fatigue</code>), "
        "not a measurement of you; the notes at the end say where it comes "
        "from.</p>".format(
            pct=_fatigue_pct(plan),
            gun=_pace(flat * plan.fatigue.start),
            end=_pace(flat * plan.fatigue.end)))


def _fatigue_ghost_clause(plan: Plan) -> str:
    """The ghost-line caption's extra clause: Tobler is slowed too."""
    if plan.fatigue.slowdown == 0:
        return ""
    return " and slowed by the same fatigue setting"


def _fatigue_footer(plan: Plan) -> str:
    """The setting actually used, at every setting, 0 included."""
    return " Fatigue set to {}%.".format(_fatigue_pct(plan))


def _fatigue_position(slowdown: float) -> str:
    """Where a setting sits against what two studies measured. The two ends
    belong to the range."""
    low, high = MEASURED_SLOWDOWN
    if slowdown < low:
        return "is below"
    if slowdown > high:
        return "is above"
    return "sits inside"


def _fatigue_method(plan: Plan) -> str:
    """The method entry for the fatigue setting: what it is, where it comes
    from and what it leaves out.

    The setting is borrowed, so the entry is flagged. The comparison with the
    studies is computed from the setting, never written, so it stays true when
    the runner changes it.
    """
    slowdown = plan.fatigue.slowdown
    position = _fatigue_position(slowdown)
    if slowdown == 0:
        title = "Fatigue is off."
        opening = ("The same ground takes the same time all day. That {} what "
                   "two studies measured:".format(position))
    else:
        title = "The fatigue setting is borrowed from other races."
        opening = (
            "The same ground takes {pct}% longer at the finish than at the "
            "start. The slowing is a straight line from the gun, and it's the "
            "same on climbs, descents and flat. Nothing here can fit it to "
            "you, because the results files only have finish times. {pct}% "
            "{position} what two studies measured:".format(
                pct=_fatigue_pct(plan), position=position))
    return (
        "<dt class=flag>" + title + "</dt>"
        "<dd>" + opening + "<ul>"
        "<li>GPS tracks of 15 runners on a shortened UTMB (Kerherv&eacute; "
        "and others, 2015) show speed falling from the first tenth of the "
        "race: about 14% slower on climbs and 34% on the flat.</li>"
        "<li>Checkpoint splits from UTMB, CCC and Javelina (Genitrini and "
        "others, 2022) show the ten fastest men slowing by about 43%, and the "
        "whole field by more.</li></ul>"
        "Both studies count time standing still as slowing, but this plan is "
        "moving time only, so both overstate how much the plan should slow. "
        "Not modelled: a delayed start to the slowing, a finishing sprint, "
        "darkness, and different rates by terrain.</dd>")


_CSS = """
:root{color-scheme:light dark}
html[data-theme=light]{--surface:#fcfcfb;--plane:#f9f9f7;--ink:#0b0b0b;
--ink2:#52514e;--ink3:#898781;--line:rgba(11,11,11,0.10);--rule:#e1e0d9;
--accent:#2a78d6;--warm:#eb6834;--night:#dcdcd6;--band:rgba(11,11,11,0.022)}
html[data-theme=dark]{--surface:#1a1a19;--plane:#0d0d0d;--ink:#ffffff;
--ink2:#c3c2b7;--ink3:#898781;--line:rgba(255,255,255,0.10);--rule:#2c2c2a;
--accent:#3987e5;--warm:#d95926;--night:#242422;--band:rgba(255,255,255,0.03)}
*{box-sizing:border-box}
body{margin:0;background:var(--plane);color:var(--ink);
font:14px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;
-webkit-font-smoothing:antialiased}
.wrap{max-width:1180px;margin:0 auto;padding:40px 16px 72px}
header.top{display:flex;justify-content:space-between;align-items:flex-start;
gap:16px;flex-wrap:wrap;margin-bottom:26px}
h1{font-size:26px;line-height:1.2;margin:0 0 6px;letter-spacing:-0.015em}
.sub{color:var(--ink2);margin:0;max-width:64ch}
button{font:inherit;font-size:13px;color:var(--ink2);background:var(--surface);
border:1px solid var(--line);border-radius:8px;padding:7px 13px;cursor:pointer}
button:hover{color:var(--ink)}
.tiles{display:grid;gap:10px;margin:0 0 20px;
grid-template-columns:repeat(auto-fit,minmax(152px,1fr))}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:10px;
padding:14px 16px}
.tile b{display:block;font-size:22px;font-weight:600;letter-spacing:-0.02em}
.tile>span{display:block;color:var(--ink2);font-size:12px;margin-top:2px}
.tile small{display:block;color:var(--ink3);font-size:11px;margin-top:4px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:12px;
padding:20px 20px 16px;margin:0 0 18px}
h2{font-size:16px;font-weight:600;margin:0 0 4px;letter-spacing:-0.01em}
h3{font-size:13px;font-weight:600;margin:20px 0 6px;color:var(--ink2)}
.lede{color:var(--ink2);margin:0 0 14px;max-width:80ch;font-size:13px}
.plot{width:100%}
.scroll{overflow-x:auto;margin-top:6px}
table{border-collapse:collapse;width:100%;font-size:12.5px;
font-variant-numeric:tabular-nums}
th{text-align:left;font-weight:600;color:var(--ink3);font-size:11px;
text-transform:uppercase;letter-spacing:0.04em;padding:0 10px 7px;
border-bottom:1px solid var(--rule);white-space:nowrap}
td{padding:7px 10px;border-bottom:1px solid var(--rule);white-space:nowrap}
th.n,td.n{text-align:right}
td.hr{font-weight:600}
td.mono{color:var(--ink2)}
tbody tr:nth-child(even){background:var(--band)}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;
margin-right:6px;vertical-align:-1px;border:1px solid var(--line)}
tr.torch-yes .dot{background:var(--ink2);border-color:var(--ink2)}
tr.torch-part .dot{border-color:var(--ink2);
background:linear-gradient(90deg,var(--ink2) 50%,transparent 50%)}
tr.torch-no .dot{background:transparent;border-color:var(--rule)}
tr.tot td{font-weight:600;border-bottom:none;border-top:1px solid var(--rule)}
.note{color:var(--ink3);font-size:12px;margin:12px 0 0;max-width:80ch}
.warn{color:var(--warm)}
.method dl{margin:0}
.method dt{font-weight:600;font-size:13px;margin-top:15px}
.method dd{margin:3px 0 0;color:var(--ink2);font-size:13px;max-width:82ch}
.method dd ul{margin:4px 0;padding-left:18px}
.method code{font-size:12px;color:var(--ink)}
.flag{border-left:2px solid var(--warm);padding-left:10px;margin-left:-12px}
footer{color:var(--ink3);font-size:12px;margin-top:26px;max-width:80ch;
border-top:1px solid var(--rule);padding-top:14px}
.dials{display:flex;flex-wrap:wrap;gap:22px;margin:0 0 20px}
.dial{flex:1 1 200px;min-width:200px}
.dial label{display:block;font-size:11px;letter-spacing:.07em;
text-transform:uppercase;color:var(--ink3)}
.dial output{display:block;margin:2px 0 6px;font-size:20px;font-weight:600;
color:var(--ink);font-variant-numeric:tabular-nums}
.dial input[type=range]{width:100%;height:22px;accent-color:var(--accent)}
.dial small{display:block;margin-top:4px;font-size:11px;line-height:1.45;
color:var(--ink3)}
button#save,button#packing,button#apply{font:inherit;padding:7px 13px;margin:0 8px 6px 0;cursor:pointer;
border:1px solid var(--rule);border-radius:6px;background:var(--plane);
color:var(--ink)}
.gearbox{accent-color:var(--accent);margin-right:4px}
.step{display:inline-flex;align-items:center;gap:3px;white-space:nowrap}
.step button{padding:0 7px;font-size:12px;line-height:1.5;border-radius:6px}
.step button:disabled{opacity:.35;cursor:default}
.step b{min-width:2.6em;text-align:center;font-weight:600}
td .open,td .reset{padding:0 7px;font-size:11px;line-height:1.6;margin-left:6px}
.mark,.at,.size{display:block;color:var(--ink2);font-size:11px;white-space:normal}
.mark:empty{display:none}
tr.sub td{white-space:normal;padding-top:2px}
.nudges{display:flex;flex-wrap:wrap;gap:8px 18px;font-size:12px;
color:var(--ink2)}
.nudges>span{display:inline-flex;align-items:center;gap:6px}
.nudges>.fold{display:none}
#fuel-table.live tbody tr{background:none}
#fuel-table.live tbody tr.alt{background:var(--band)}
@media (max-width:760px){
#fuel-table.live th:nth-child(3),#fuel-table.live th:nth-child(4),
#fuel-table.live td.dialcol{display:none}
#fuel-table.live .nudges>.fold{display:inline-flex}}
@media print{button{display:none}.card{break-inside:avoid}}
"""

_JS_BASE = """
var CONFIG={responsive:true,displayModeBar:false};
function paint(mode){
  document.documentElement.setAttribute('data-theme',mode);
  document.getElementById('mode').textContent=
    (mode==='dark'?'Light':'Dark')+' mode';
  Object.keys(FIGS).forEach(function(id){
    var f=FIGS[id][mode];
    Plotly.react(id,f.data,f.layout,CONFIG);
  });
}
var start='light';
try{
  if(window.matchMedia&&
     window.matchMedia('(prefers-color-scheme: dark)').matches){start='dark';}
  var saved=localStorage.getItem('legwork-mode');
  if(saved==='dark'||saved==='light'){start=saved;}
}catch(e){}
paint(start);
document.getElementById('mode').addEventListener('click',function(){
  var now=document.documentElement.getAttribute('data-theme');
  var next=now==='dark'?'light':'dark';
  try{localStorage.setItem('legwork-mode',next);}catch(e){}
  paint(next);
});
"""

_JS_MODEL = """
/* ----- The model -----
   Pure functions of the payload R and a state S, touching neither the document
   nor Plotly, so the tests can run them in Node against Python. S is
   {master:{<dial key>:value}, over:{<leg>:{credit,mix}}, nudge:{<leg>:[d,...]}},
   keyed by the 1-based leg index exactly as Python keys its overrides. Every
   number below is a lookup, a count times a per-unit constant, or a comparison
   with a bound the solver was held to. No search, no price, no estimate. */
function legAt(R,idx){
  for(var i=0;i<R.legs.length;i++){if(R.legs[i].index===idx){return i;}}
  return -1;
}
function legPosition(R,i,S){
  var leg=R.legs[i],o=S.over[leg.index]||{},
      credit=!leg.credit?0:(o.credit!=null?o.credit:S.master.station_carbs_g),
      exact=o.mix!=null,mix=exact?o.mix:S.master.drink_mix_per_leg;
  return {credit:credit,mix:mix,pinned:o.credit!=null||exact,
          key:credit.toFixed(0)+(exact?'=':'x')+mix.toFixed(0)};
}
function legCounts(R,i,S){
  var pos=legPosition(R,i,S),g=R.grids[i],base=g.counts[pos.key];
  if(!base){return null;}
  var d=S.nudge[R.legs[i].index]||[],counts=[],applied=[];
  for(var k=0;k<base.length;k++){
    var n=Math.max(0,base[k]+(d[k]||0));
    counts.push(n);applied.push(n-base[k]);
  }
  return {pos:pos,base:base,counts:counts,applied:applied,
          target:g.targets[pos.credit.toFixed(0)]};
}
function mixCount(R,c){
  var m=0;
  for(var k=0;k<c.length;k++){if(R.products[k].drink_mix){m+=c[k];}}
  return m;
}
function caffeineFlag(mg,floor,ceiling){
  if(floor<=0){return mg>1e-9?mg.toFixed(0)+' mg off the clock':'';}
  if(mg<floor-1e-9){return (floor-mg).toFixed(0)+' mg short of the spike';}
  if(mg>ceiling+1e-9){return (mg-floor).toFixed(0)+' mg over the spike';}
  return '';
}
function capFlag(total,cap){
  return total>cap+1e-9?
    total.toFixed(0)+' mg, above the '+cap.toFixed(0)+' mg cap':'';
}
function nudgeWords(R,applied){
  var w=[];
  for(var k=0;k<applied.length;k++){
    var d=applied[k];
    if(d){w.push(Math.abs(d)+' '+(d>0?'more':'fewer')+' '+R.products[k].name);}
  }
  return w.join(', ');
}
function legSums(R,i,c,fluid){
  var leg=R.legs[i],h=leg.hours,b=R.bands.sodium,
      r={carbs:0,weight:0,kcal:0,sodium:0,caffeine:0,units:0,ml:0,
         mixUnits:0,items:[]};
  for(var k=0;k<R.products.length;k++){
    var p=R.products[k],n=c[k];
    if(!n){continue;}
    r.carbs+=n*p.carbs_g;r.weight+=n*p.unit_g;r.kcal+=n*p.kcal;
    r.sodium+=n*p.sodium_mg;r.caffeine+=n*p.caffeine_mg;
    r.units+=n;r.ml+=n*p.ml_per_unit;
    if(p.ml_per_unit>0){r.mixUnits+=n;}
    r.items.push(k);
  }
  /* Heaviest contribution first, as LegFuel.items sorts. Both sorts are
     stable, so ties keep shelf order in each. */
  r.items.sort(function(a,b){
    return R.products[b].carbs_g*c[b]-R.products[a].carbs_g*c[a];
  });
  r.names=r.items.map(function(k){
    return c[k]+' \\u00d7 '+R.products[k].name;
  });
  r.mix=mixCount(R,c);
  r.rate=h>0?r.carbs/h:0;
  r.sodiumRate=h>0?r.sodium/h:0;
  r.fluidMl=fluid*h;
  r.perMix=r.mixUnits?r.fluidMl/r.mixUnits:null;
  r.strong=r.mixUnits&&r.ml>r.fluidMl?'strong':'';
  r.sodiumFlag=h<=0?'':
    (r.sodiumRate<b[0]?'low':(r.sodiumRate>b[1]?'high':''));
  r.caffeineFlag=caffeineFlag(r.caffeine,leg.caffeine[0],leg.caffeine[1]);
  return r;
}
function tickFrom(ticks,v,d){
  /* The next tick strictly above or below v, or null past the end. */
  var j;
  if(d>0){for(j=0;j<ticks.length;j++){if(ticks[j]>v){return ticks[j];}}}
  else{for(j=ticks.length-1;j>=0;j--){if(ticks[j]<v){return ticks[j];}}}
  return null;
}
function stepState(R,S,act,idx,k,d){
  /* One press of a stepper. A dial press pins the leg at the tick it lands
     on; a nudge press moves the count shown by one and stores the delta from
     the solved base, so it survives the leg's dials moving. Returns whether
     anything changed. */
  var i=legAt(R,idx),lc=legCounts(R,i,S),v;
  if(!lc){return false;}
  if(act==='credit'||act==='mix'){
    if(act==='credit'&&!R.legs[i].credit){return false;}
    v=act==='credit'?
      tickFrom(R.grids[i].station_carbs,lc.pos.credit,d):
      tickFrom(R.grids[i].drink_mix,mixCount(R,lc.counts),d);
    if(v===null){return false;}
    var o=S.over[idx]||{credit:null,mix:null};
    o[act]=v;
    S.over[idx]=o;
    return true;
  }
  var n=lc.counts[k]+d;
  if(n<0||R.products[k].drink_mix){return false;}
  var nd=S.nudge[idx]||R.products.map(function(){return 0;});
  nd[k]=n-lc.base[k];
  S.nudge[idx]=nd;
  return true;
}
function csvField(s){
  s=String(s);
  return /[",\\r\\n]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s;
}
function checkpointText(R,S,excluded){
  /* checkpoint.dumps, written again. Masters, then per-leg credits, counts
     and nudges, each by leg, nudges in shelf order; then the kit. */
  var lines=['setting,value'],idx=R.legs.map(function(l){return l.index;});
  R.dials.forEach(function(d){lines.push(d.key+','+S.master[d.key]);});
  idx.forEach(function(j){
    var o=S.over[j];
    if(o&&o.credit!=null){lines.push('station_carbs_g.'+j+','+o.credit);}
  });
  idx.forEach(function(j){
    var o=S.over[j];
    if(o&&o.mix!=null){lines.push('drink_mix_per_leg.'+j+','+o.mix);}
  });
  idx.forEach(function(j){
    (S.nudge[j]||[]).forEach(function(d,k){
      if(d){lines.push(csvField('nudge.'+j+'.'+R.products[k].name)+','+d);}
    });
  });
  excluded.forEach(function(name){
    lines.push('exclude_gear,'+csvField(name));
  });
  return lines.join('\\n')+'\\n';
}
function hm(seconds){
  var t=Math.round(seconds/60),m=t%60;
  return Math.floor(t/60)+':'+(m<10?'0':'')+m;
}
function packTotals(R,counts){
  /* Summed in shelf order, as packing._totals does, so the last digit agrees. */
  var t={units:0,carbs:0,sodium:0,caffeine:0,grams:0};
  R.products.forEach(function(p,k){
    var n=counts[k];
    t.units+=n;t.carbs+=p.carbs_g*n;t.sodium+=p.sodium_mg*n;
    t.caffeine+=p.caffeine_mg*n;t.grams+=p.unit_g*n;
  });
  return t;
}
function packingText(R,S,excluded){
  /* packing.packing_csv, written again from the page's own counts: the whole
     pack first, then what each leg eats. */
  var rows=[['section','leg','from','to','time','km','climb_m','item',
             'category','units','carbs_g','sodium_mg','caffeine_mg','grams']],
      blank=['','','','','',''],race=R.products.map(function(){return 0;}),
      legs=[];
  function food(section,cols,p,n){
    return [section].concat(cols,[p.name,p.category,n,
      (p.carbs_g*n).toFixed(1),(p.sodium_mg*n).toFixed(0),
      (p.caffeine_mg*n).toFixed(0),(p.unit_g*n).toFixed(1)]);
  }
  function totals(t){
    return [t.units,t.carbs.toFixed(1),t.sodium.toFixed(0),
            t.caffeine.toFixed(0),t.grams.toFixed(1)];
  }
  for(var i=0;i<R.legs.length;i++){
    var c=legCounts(R,i,S).counts;
    legs.push(c);
    c.forEach(function(n,k){race[k]+=n;});
  }
  R.products.forEach(function(p,k){
    if(race[k]){rows.push(food('pack: food',blank,p,race[k]));}
  });
  var all=packTotals(R,race),packG=0;
  rows.push(['pack: food'].concat(blank,['All food',''],totals(all)));
  [['pack','pack: gear'],['worn','worn'],['hand','in hand']].forEach(
    function(place){
      (R.gear.items||[]).forEach(function(g){
        if(g.carried!==place[0]||excluded.indexOf(g.name)>=0){return;}
        if(place[0]==='pack'){packG+=g.grams;}
        rows.push([place[1]].concat(blank,[g.name,
          g.mandatory?'mandatory':'optional',1,'','','',g.grams.toFixed(1)]));
      });
    });
  rows.push(['pack total'].concat(blank,['On your back at the start',
    '','','','','',(all.grams+packG).toFixed(1)]));
  R.legs.forEach(function(leg,i){
    var cols=[leg.index,leg.start_name,leg.name,hm(leg.seconds),
              leg.distance_km.toFixed(1),leg.ascent.toFixed(0)];
    R.products.forEach(function(p,k){
      if(legs[i][k]){rows.push(food('leg',cols,p,legs[i][k]));}
    });
    rows.push(['leg total'].concat(cols,['Leg '+leg.index+' total',''],
                                   totals(packTotals(R,legs[i]))));
  });
  return rows.map(function(r){return r.map(csvField).join(',');})
             .join('\\n')+'\\n';
}
"""

_JS_PAGE = """
/* ----- The page -----
   The document side of the model: read the three dials into the state, hand
   each leg to legCounts and legSums, write what comes back into the table, the
   summary and both serialisations of every retuned figure, then paint once. */
function colIndex(table,label){
  var cells=table.tHead.rows[0].cells;
  for(var j=0;j<cells.length;j++){
    if(cells[j].textContent.trim().indexOf(label)===0){return j;}
  }
  console.warn('retune: no column headed '+label);
  return -1;
}
function fmt(n,dp){
  return n.toLocaleString('en-GB',
    {minimumFractionDigits:dp,maximumFractionDigits:dp});
}
function signed(n,dp){return (n>=0?'+':'')+fmt(n,dp);}
function fill(cell,text,small,flag){
  /* Text, then an optional <small> and an optional warning word, built as
     nodes so a product name is never read as markup. */
  cell.textContent=text;
  [[small,'small',''],[flag,'span','warn']].forEach(function(p){
    if(!p[0]){return;}
    var el=document.createElement(p[1]);
    if(p[2]){el.className=p[2];}
    el.textContent=p[0];
    if(cell.textContent){cell.appendChild(document.createTextNode(' '));}
    cell.appendChild(el);
  });
}
var EXCLUDED={},COL={},STATE={master:{},over:{},nudge:{}};
function steppers(table,R,i,lc,r){
  /* Every stepper for one leg -- its column and its folded copy alike --
     shows what the leg carries now, and a button with nowhere to go is
     disabled rather than silently ignored. */
  var g=R.grids[i];
  Array.prototype.forEach.call(
    table.querySelectorAll('.step[data-leg="'+R.legs[i].index+'"]'),
    function(st){
      var act=st.getAttribute('data-act'),b=st.getElementsByTagName('button'),
          k=parseInt(st.getAttribute('data-k'),10),v,lo,hi;
      if(act==='credit'){
        v=fmt(lc.pos.credit,0)+' g';
        lo=tickFrom(g.station_carbs,lc.pos.credit,-1)===null;
        hi=tickFrom(g.station_carbs,lc.pos.credit,1)===null;
      }else if(act==='mix'){
        v=String(r.mix);
        lo=tickFrom(g.drink_mix,r.mix,-1)===null;
        hi=tickFrom(g.drink_mix,r.mix,1)===null;
      }else{
        v=String(lc.counts[k]);lo=lc.counts[k]<=0;hi=false;
      }
      st.getElementsByTagName('b')[0].textContent=v;
      b[0].disabled=lo;b[1].disabled=hi;
    });
}
function retune(){
  if(!window.RETUNE){return;}
  var R=RETUNE,S=STATE;
  R.dials.forEach(function(d){
    var v=d.values[parseInt(document.getElementById('dial-'+d.key).value,10)];
    S.master[d.key]=v;
    document.getElementById('out-'+d.key).textContent=fmt(v,0)+' '+d.unit;
  });
  var fluid=S.master.fluid_ml_per_hour,floorG=R.gear.pack_g;
  Object.keys(EXCLUDED).forEach(function(name){
    if(EXCLUDED[name]){floorG-=R.gear.optional[name];}
  });

  var rows=[],tot={carbs:0,target:0,weight:0,kcal:0,units:0,sodium:0,
                   caffeine:0,hours:0,ml:0,fluid:0,credit:0,mix:0};
  for(var i=0;i<R.legs.length;i++){
    var lc=legCounts(R,i,S);
    if(!lc){console.warn('retune: no grid point for leg '+R.legs[i].index);return;}
    var r=legSums(R,i,lc.counts,fluid);
    r.lc=lc;r.target=lc.target;
    rows.push(r);
    tot.carbs+=r.carbs;tot.target+=r.target;tot.weight+=r.weight;
    tot.kcal+=r.kcal;tot.units+=r.units;tot.sodium+=r.sodium;
    tot.caffeine+=r.caffeine;tot.hours+=R.legs[i].hours;tot.ml+=r.ml;
    tot.fluid+=r.fluidMl;tot.credit+=lc.pos.credit;tot.mix+=r.mix;
  }
  var cap=capFlag(tot.caffeine,R.bands.caffeine_cap);

  /* The table. A leg row is found by its leg and a cell by its header, so a
     renamed column is loud. The total row opens with a two-column cell, so
     each of its cells sits one to the left of its header. */
  var table=document.getElementById('fuel-table');
  if(table){
    var running=0;
    rows.forEach(function(r,i){
      var lc=r.lc,tr=table.querySelector(
        'tr.leg[data-leg="'+R.legs[i].index+'"]');
      if(!tr){return;}
      running+=r.caffeine;
      var put=function(field,text,small,flag){
        if(COL[field]>=0){fill(tr.cells[COL[field]],text,small,flag);}
      };
      put('target',fmt(r.target,0)+' g');
      put('carried',fmt(r.carbs,0)+' g');
      put('miss',signed(r.carbs-r.target,1)+' g');
      put('rate',fmt(r.rate,0));
      put('sodium',fmt(r.sodiumRate,0),'',r.sodiumFlag);
      put('fluid',fmt(r.fluidMl,0)+' ml',
          r.perMix===null?'':fmt(r.perMix,0)+'/mix',r.strong);
      put('caffeine',r.caffeine?
          fmt(r.caffeine,0)+' of '+fmt(running,0)+' mg':'\\u2014',
          '',r.caffeineFlag);
      put('weight',fmt(r.weight,0)+' g');
      put('allocation',r.names.join(', ')||'\\u2014');
      var words=[],nudged=nudgeWords(R,lc.applied);
      if(lc.pos.pinned){words.push('set by hand');}
      if(nudged){words.push(nudged);}
      tr.querySelector('.mark').textContent=words.join('; ');
      var reset=tr.querySelector('button.reset');
      if(reset){reset.hidden=!words.length;}
      steppers(table,R,i,lc,r);
    });
    var tt=table.querySelector('tr.tot');
    if(tt){
      var putTot=function(field,text,small,flag){
        if(COL[field]>0){fill(tt.cells[COL[field]-1],text,small,flag);}
      };
      fill(tt.cells[1],fmt(tot.credit,0)+' g');
      fill(tt.cells[2],fmt(tot.mix,0));
      putTot('target',fmt(tot.target,0)+' g');
      putTot('carried',fmt(tot.carbs,0)+' g');
      putTot('miss',signed(tot.carbs-tot.target,1)+' g');
      putTot('rate',fmt(tot.hours?tot.carbs/tot.hours:0,0));
      putTot('sodium',fmt(tot.hours?tot.sodium/tot.hours:0,0));
      putTot('fluid',fmt(tot.fluid,0)+' ml');
      putTot('caffeine',cap?'':fmt(tot.caffeine,0)+' mg','',cap);
      putTot('weight',fmt(tot.weight,0)+' g');
      putTot('allocation',fmt(tot.kcal,0)+' kcal, '+fmt(tot.units,0)+
             ' units');
    }
  }

  /* The summary. */
  function set(id,text){
    var el=document.getElementById(id);
    if(el){el.textContent=text;}
  }
  set('s-carbs',fmt(tot.carbs,0)+' g');
  set('s-target',fmt(tot.target,0)+' g, '+
      signed(tot.carbs-tot.target,1)+' g out');
  set('s-units',fmt(tot.units,0)+' units');
  set('s-weight',fmt(tot.weight/1000,2)+' kg');
  set('s-kcal',fmt(tot.kcal,0)+' kcal');
  set('s-caffeine',cap||fmt(tot.caffeine,0)+' mg');
  set('s-fluid',fmt(fluid,0)+' ml/h, '+fmt(tot.fluid/1000,1)+
      ' litres drunk, '+fmt(tot.ml/1000,1)+' litres of it mixed');
  set('s-pack',fmt((floorG+tot.weight)/1000,2)+' kg');

  /* Both serialisations, then the one painter. The series are Python's:
     trace s is product R.series[s], and the trace after the last of them is
     the leg targets, which move with each leg's credit and are retuned,
     never overwritten. */
  ['light','dark'].forEach(function(mode){
    var f=FIGS['fig-fuel'];
    if(f){
      R.series.forEach(function(k,s){
        f[mode].data[s].y=rows.map(function(r){
          return r.lc.counts[k]*R.products[k].carbs_g;
        });
        f[mode].data[s].customdata=rows.map(function(r){
          return r.lc.counts[k];
        });
      });
      f[mode].data[R.series.length].y=rows.map(function(r){return r.target;});
    }
    var so=FIGS['fig-sodium'];
    if(so){
      so[mode].data[0].y=rows.map(function(r){return r.sodiumRate;});
      so[mode].data[0].text=rows.map(function(r){return r.sodiumFlag;});
    }
    var pk=FIGS['fig-pack'];
    if(pk){
      var left=tot.weight,y=[floorG+left];
      for(var i=0;i<rows.length;i++){left-=rows[i].weight;y.push(floorG+left);}
      pk[mode].data[0].y=y;
      pk[mode].layout.shapes[0].y0=floorG;
      pk[mode].layout.shapes[0].y1=floorG;
      pk[mode].layout.annotations[0].y=floorG;
      pk[mode].layout.annotations[0].text=
        'gear: '+fmt(floorG,0)+' g, never eaten';
    }
  });
  paint(document.documentElement.getAttribute('data-theme'));
}
function download(text,name){
  var blob=new Blob([text],{type:'text/csv'}),a=document.createElement('a');
  a.href=URL.createObjectURL(blob);
  a.download=name;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(a.href);
}
function excludedNames(){
  return Object.keys(EXCLUDED).filter(function(n){return EXCLUDED[n];});
}
function saveCheckpoint(){
  download(checkpointText(RETUNE,STATE,excludedNames()),'checkpoint.csv');
}
function savePacking(){
  download(packingText(RETUNE,STATE,excludedNames()),'packing_list.csv');
}
function applyToCards(){
  /* Only under `legwork serve`, which marks the page as it sends
     it. The file on disk never gets here, so it never fetches anything. */
  var b=document.getElementById('apply'),
      st=document.getElementById('apply-status');
  b.disabled=true;
  st.textContent=' Rebuilding the report, cue cards and packing list\\u2026';
  fetch('/apply',{method:'POST',
                  body:checkpointText(RETUNE,STATE,excludedNames())})
    .then(function(r){return r.json();})
    .then(function(j){
      if(!j.ok){throw new Error(j.error);}
      st.textContent=' Done. Reloading\\u2026';
      window.location.reload();
    })
    .catch(function(err){
      b.disabled=false;
      st.textContent=' Could not rebuild: '+err.message;
    });
}
function press(e){
  /* One listener for the whole table: open, reset, or one stepper press. */
  var b=e.target.closest?e.target.closest('button'):null;
  if(!b||b.disabled){return;}
  var ft=document.getElementById('fuel-table'),
      idx=parseInt(b.closest('tr').getAttribute('data-leg'),10);
  if(b.classList.contains('open')){
    var sub=ft.querySelector('tr.sub[data-leg="'+idx+'"]'),show=sub.hidden;
    sub.hidden=!show;
    b.setAttribute('aria-expanded',show?'true':'false');
    return;
  }
  if(b.classList.contains('reset')){
    delete STATE.over[idx];
    delete STATE.nudge[idx];
    retune();
    return;
  }
  var st=b.closest('.step');
  if(st&&stepState(RETUNE,STATE,st.getAttribute('data-act'),
                   parseInt(st.getAttribute('data-leg'),10),
                   parseInt(st.getAttribute('data-k'),10),
                   parseInt(b.getAttribute('data-d'),10))){
    retune();
  }
}
if(window.RETUNE){
  /* Open where Python left off: the checkpoint's per-leg rows are in the
     payload, so the page and the plan beneath it agree on arrival. */
  RETUNE.legs.forEach(function(l){
    if(l.set.credit!=null||l.set.mix!=null){
      STATE.over[l.index]={credit:l.set.credit,mix:l.set.mix};
    }
    if(l.set.nudges.some(function(d){return d;})){
      STATE.nudge[l.index]=l.set.nudges.slice();
    }
  });
  var ft=document.getElementById('fuel-table');
  Object.keys(RETUNE.columns).forEach(function(field){
    COL[field]=ft?colIndex(ft,RETUNE.columns[field]):-1;
  });
  RETUNE.dials.forEach(function(d){
    document.getElementById('dial-'+d.key)
      .addEventListener('input',retune);
  });
  Array.prototype.forEach.call(
    document.querySelectorAll('input.gearbox'),function(box){
      box.addEventListener('change',function(){
        EXCLUDED[box.value]=box.checked;
        retune();
      });
    });
  if(ft){ft.addEventListener('click',press);}
  document.getElementById('reset-all').addEventListener('click',function(){
    STATE.over={};
    STATE.nudge={};
    retune();
  });
  document.getElementById('save').addEventListener('click',saveCheckpoint);
  document.getElementById('packing').addEventListener('click',savePacking);
  if(window.LEGWORK_SERVE){
    var ap=document.getElementById('apply');
    ap.hidden=false;
    ap.addEventListener('click',applyToCards);
    document.getElementById('apply-how').hidden=true;
  }
  retune();
}
"""

#: One script, in three parts: the painter, the model the tests run in
#: Node, and the page that joins the model to the document.
_JS = _JS_BASE + _JS_MODEL + _JS_PAGE


_SHELL = """<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{TITLE}}</title>
<style>{{CSS}}</style>
</head>
<body>
<div class="wrap">{{BODY}}</div>
<script>{{PLOTLY}}</script>
<script>var FIGS={{FIGS}};var RETUNE={{RETUNE}};{{JS}}</script>
</body>
</html>
"""


def build_html(
    route: Route,
    plan: Plan,
    climbs: list[Climb],
    fields: dict[int, Field],
    dark: list[tuple[dt.datetime, dt.datetime]],
    stations: list[Station] | None = None,
    fuel: FuelPlan | None = None,
    gear: GearList | None = None,
    grid: tuple[LegGrid, ...] | None = None,
    weather: CourseWeather | None = None,
    crosscheck: CrossCheck | None = None,
    title: str | None = None,
    advertised_km: float | None = None,
    advertised_ascent_m: float | None = None,
) -> str:
    """Render the whole report to a single HTML string.

    `stations`, `fuel` and `gear` are optional and independent. A course file
    with no waypoints still produces the full pacing report; so does a run with
    no product table and no kit list. The cards that have no data simply do not
    appear, which is the same rule the rest of the package follows: a race is not
    required to publish everything this one does. Pack weight needs both a
    product table and a kit list, so it appears only when both are present.
    `weather` adds a tile, four columns, a card and a line on the elevation
    profile, and nothing else. `crosscheck` holds that forecast against other
    models: words on the card and the tile, and the models' point in the
    footer. Without it the card says where to save the models from.
    """
    figures: dict[str, tuple[go.Figure, go.Figure]] = {}

    def add(div_id: str, builder) -> None:
        figures[div_id] = (builder(theme.LIGHT), builder(theme.DARK))

    add("fig-elevation",
        lambda p: charts.elevation_profile(
            plan, p, dark=dark, climbs=climbs, stations=stations,
            weather=weather))
    if weather is not None:
        add("fig-feels",
            lambda p: charts.feels_like(plan, weather, p, dark=dark))
    add("fig-map", lambda p: charts.route_map(plan, p))
    add("fig-strips", lambda p: charts.segment_strips(plan, p))
    add("fig-climbs", lambda p: charts.climb_inventory(climbs, plan, p))
    add("fig-gradient", lambda p: charts.gradient_distribution(route, p))
    add("fig-ghost", lambda p: charts.ghost_line(plan, p))

    if fuel is not None:
        add("fig-fuel", lambda p: charts.fuel_stack(fuel, p))
        add("fig-sodium", lambda p: charts.sodium_rate(fuel, p))
        if gear is not None:
            add("fig-pack", lambda p: charts.pack_weight(fuel, gear, p))

    comparable = [f for f in fields.values() if f.comparable]
    others = [f for f in fields.values() if not f.comparable]
    for field in comparable + others:
        add(
            "fig-field-{}".format(field.year),
            (lambda f: lambda p: charts.field_position(
                f, plan.target_hours, p))(field),
        )

    rows = pacing_rows(plan, dark, weather)
    dark_hours = sum((b - a).total_seconds() for a, b in dark) / 3600.0
    torch_segments = sum(1 for r in rows if r["torch"] != "no")
    biggest = max((c for c in climbs if c.is_climb), key=lambda c: c.gain,
                  default=None)
    total_km = sum(r["km"] for r in rows)
    m = plan.model
    summit = float(route.ele.max())
    display_title = (
        title.strip() if title and title.strip()
        else (route.name.strip() if route.name else "Race pacing plan")
    )
    hours_label = "{:g}".format(plan.target_hours)
    biggest_tile = (
        _tile("{:,.0f} m".format(biggest.gain), "Biggest climb",
              "km {:.0f} to {:.0f}".format(biggest.start_km, biggest.end_km))
        if biggest is not None else
        _tile("None &ge; 150 m", "Biggest climb", "no sustained climb")
    )

    fuel_tiles = ""
    if fuel is not None:
        longest = max(fuel.legs, key=lambda lf: lf.leg.hours)
        fuel_tiles = (
            _tile("{:.1f} kg".format(fuel.total_weight_g / 1000.0),
                  "Food carried",
                  "{:,.0f} g of carbohydrate".format(fuel.total_carbs))
            + _tile("{:.1f} h".format(longest.leg.hours), "Longest gap",
                    "km {:.0f} to {:.0f}, no food on the way".format(
                        longest.leg.start_km, longest.leg.end_km))
        )
        if gear is not None:
            fuel_tiles += _tile(
                "{:.1f} kg".format(
                    pack_weight_g(fuel.total_weight_g, gear) / 1000.0),
                "On your back at km 0",
                "{:,.0f} g food, {:,.0f} g gear, no fluid".format(
                    fuel.total_weight_g, gear.pack_g))

    weather_tile = ""
    weather_card = ""
    plan_weather = ""
    coldest = weather.coldest if weather is not None else None
    if coldest is not None:
        weather_tile = _tile(_temp(coldest.feels_c), "Coldest feels-like",
                             _coldest_note(coldest, crosscheck))
    if weather is not None:
        weather_card = _card("fig-feels", "How cold it will feel",
                             _weather_lede(weather, crosscheck,
                                           _models_url(route, plan, weather)),
                             _weather_note(weather))
        plan_weather = (
            " <b>Air</b> is the range at your height over the hour, "
            "<b>Feels</b> its coldest point, <b>Wind</b> the forecast at "
            "mid-hour, and <b>above</b> means part of the hour is above the "
            "freezing level.")

    elevation_lede = (
        "The shaded bands are the {} hours, numbered along the top; the "
        "strip above them marks the hours in the dark. Hover anywhere for the "
        "hour and the time you should be there.".format(len(rows))
    )
    if stations:
        elevation_lede += (
            " Dark dots are the {} aid stations; hover one for what it "
            "has and when it closes.".format(len(stations))
        )
    if weather is not None and any(
            not math.isnan(h.freezing_m) for h in weather.hours):
        elevation_lede += (
            " The dashed line is the forecast's freezing level: above it, "
            "the air is below zero."
        )

    median_step = (
        float(np.median(route.step[1:])) if len(route.step) > 1 else 0.0
    )
    max_raw_grad_pct = (
        float(np.max(np.abs(route.gradient[1:])) * 100.0)
        if len(route.gradient) > 1 else 0.0
    )
    gradient_lede = (
        "Measured every 100 m. At the track's raw {:.1f} m median spacing, "
        "GPS noise shows gradients up to {:,.0f}%, which says more about the "
        "recording than the mountain.".format(median_step, max_raw_grad_pct)
        if max_raw_grad_pct > 100.0 else
        "Measured every 100 m across the resampled course (raw track median "
        "spacing {:.1f} m).".format(median_step)
    )

    parts = [
        "<header class=top><div>"
        "<h1>{} &mdash; a {}-hour plan</h1>"
        "<p class=sub>".format(escape(display_title), hours_label)
        + plan.start_time.strftime("Start %A %d %B %Y, %H:%M") + ". Finish "
        + plan.finish_time.strftime("%A %H:%M")
        + ". One segment per hour of the target, sized by the terrain rather "
        "than by distance.</p></div>"
        "<button id=mode type=button>Dark mode</button></header>",

        "<div class=tiles>"
        + _tile("{:.1f} km".format(route.dist[-1] / 1000.0), "Distance",
                "measured from the GPX")
        + _tile("{:,.0f} m".format(route.total_ascent), "Ascent",
                "smoothed; {:,.0f} m raw".format(route.total_ascent_raw))
        + _tile(_hms(plan.total_seconds), "Target", "moving time only")
        + _tile("{:.1f} km/h".format(total_km / plan.target_hours), "Average",
                "climbing included")
        + _tile("{:.1f} h".format(dark_hours), "In darkness",
                "{} of {} hours".format(torch_segments, len(rows)))
        + biggest_tile
        + weather_tile
        + fuel_tiles
        + "</div>",

        _card("fig-elevation", "The course, hour by hour", elevation_lede),

        weather_card,

        "<section class=card><h2>The plan</h2>"
        "<p class=lede>Where to be and when. The rows add up exactly to the "
        "course totals. <b>Torch</b> marks the hours after dusk." + plan_weather
        + "</p>" + _table_html(rows) + _fatigue_note(plan) + "</section>",

        _card("fig-map", "The loop" if route.is_loop else "The route",
              "Coloured by elevation, not by hour: {} hours would need "
              "{} colours. Ringed markers are the hour boundaries; hover "
              "one for its time.".format(hours_label, len(rows))),

        _card("fig-strips", "Each hour on its own",
              "Same vertical scale throughout, so the hours compare at a "
              "glance. Red climbs, blue descends; stronger colour means a "
              "bigger net change."),

        _card("fig-climbs", "What actually goes up",
              "Real climbs only: at least 150 m of vertical, with 25 m of "
              "slack so a dip inside a long climb does not split it.",
              "<h3>The same thing as numbers</h3>"
              + _climb_table_html(climbs, plan)),

        _card("fig-gradient", "How steep it really is", gradient_lede),

        _card("fig-ghost", "Two models, one course",
              "Jones-Ross sets the plan. Tobler's hiking function runs "
              "alongside, scaled to the same {} hours{}. Where they agree "
              "the plan is solid; where they split, it is a guess.".format(
                  hours_label, _fatigue_ghost_clause(plan))),
    ]

    if stations:
        legs_html = ""
        if fuel is not None:
            food_legs = [lf.leg for lf in fuel.legs]
            legs_html = (
                "<h3>The legs between them</h3>"
                + _leg_table_html(food_legs)
                + "<p class=note>A leg runs from one food stop to the next: "
                "{} of the {} stations have food, so with the start and finish "
                "that makes {} legs. That is the stretch you carry food "
                "across, so fuelling is planned per leg, not per "
                "hour.</p>".format(
                    sum(1 for st in stations if st.has(FOOD)),
                    len(stations), len(food_legs))
            )
        parts.append(
            "<section class=card><h2>Aid stations</h2>"
            "<p class=lede>From the course file: the name, what is there, "
            "and the cut-off. Kilometre and height come from the nearest "
            "point on the track, because the waypoints record zero elevation. "
            "<b>Every ETA is moving time</b>: each stop pushes that arrival, "
            "and every later one, back &mdash; and eats into the "
            "cut-offs.</p>"
            + _station_table_html(stations) + legs_html + "</section>"
        )

    retune = "null"
    if fuel is not None:
        t = fuel.targets
        parts.append(
            "<section class=card><h2>What is on the shelf</h2>"
            "<p class=lede>Per unit as sold. Sodium is shown in mg and as "
            "salt (salt is sodium &times;2.5), since many nutrition labels "
            "print salt and guidelines use sodium. Carbs per gram decide "
            "what gets carried.</p>"
            + _product_table_html(list(fuel.products)) + "</section>"
        )

        if grid:
            payload = _retune_payload(fuel, grid, gear)
            retune = _script_json(json.dumps(payload, separators=(",", ":")))
            parts.append(_retune_card(fuel, grid, gear))

        parts.append(_card(
            "fig-fuel", "Carbohydrate, leg by leg",
            "One stack per leg, one colour per product. The dash is the "
            "leg\u2019s target at {:.0f} g per hour of moving time. Every "
            "whole-unit combination is checked, so the maths is exact; the "
            "judgement is in the costs it is given &mdash; see the notes at "
            "the end.".format(t.carbs_per_hour),
            "<h3>The same thing as numbers</h3>"
            + _fuel_table_html(fuel, live=bool(grid))
            + "<p class=note>{}Target is after the station credit, the "
            "Credit column, which goes to the leg that <em>starts</em> at a "
            "food station &mdash; so leg 1 pays in full. Fluid is {:.0f} ml "
            "an hour of moving time, with the water each drink-mix sachet "
            "gets; a leg without enough is marked <span class=warn>strong"
            "</span>. Dilute is fine: drink plain water alongside.{} "
            "Caffeine is this leg's share of the running total; see the "
            "caffeine card.</p>".format(
                "Any row can be set by hand: <b>edit</b> opens a stepper "
                "for each product, an edited row says so, and <b>reset</b> "
                "puts it back on the dials. "
                if grid else "",
                t.fluid_ml_per_hour,
                " {} of the {} legs come out strong.".format(
                    len(fuel.concentrated_legs), len(fuel.legs))
                if fuel.concentrated_legs else "",
            ),
        ))

        flagged = fuel.flagged_legs
        salts = " and ".join(
            "the " + escape(p.name) for p in fuel.products if p.is_electrolyte)
        parts.append(_card(
            "fig-sodium", "Sodium, solved within a band",
            "The band is generic guidance, {:.0f} to {:.0f} mg per hour, "
            "and the plan is solved to stay inside it. Without a sweat rate "
            "or humidity, aiming at a particular number inside it would be "
            "false precision.{}{}".format(
                t.sodium_band[0], t.sodium_band[1],
                " What makes it work is {}: every other sodium source comes "
                "with carbs, and the carbs are already spoken for.".format(
                    salts) if salts else "",
                " {} of the {} legs fall outside the band.".format(
                    len(flagged), len(fuel.legs)) if flagged else ""),
        ))

        if fuel.spikes:
            n_spikes = len(fuel.spikes)
            spike_heading = (
                "One caffeine spike, not a drip" if n_spikes == 1
                else "Two caffeine spikes, not a drip" if n_spikes == 2
                else "{} caffeine spikes, not a drip".format(n_spikes)
            )
            parts.append(
                "<section class=card><h2>{}</h2><p class=lede>{:.0f} mg of a {:.0f} mg ceiling, in "
                "{} {}: one as the light goes, one in the low between "
                "{:%H:%M} and {:%H:%M} (when reached). Each is swallowed {:.0f} minutes early "
                "so it kicks in on time. Both timings are assumptions.</p>"
                "<p class=note>The leg column is only a guide: it comes from "
                "stop-free ETAs. The swallow time is not, because dusk comes "
                "when it comes, wherever you are. So <strong>the time is the "
                "instruction</strong>: take it when your watch says "
                "{}.</p>".format(
                    spike_heading,
                    fuel.total_caffeine_mg, t.caffeine_cap_mg,
                    n_spikes, "dose" if n_spikes == 1 else "doses",
                    dt.datetime.combine(dt.date.today(), CIRCADIAN_LOW[0]),
                    dt.datetime.combine(dt.date.today(), CIRCADIAN_LOW[1]),
                    t.caffeine_onset_min,
                    fuel.spikes[0].swallow.strftime("%H:%M"))
                + _spike_table_html(fuel) + "</section>"
            )

        if len(fuel.carry) > 1:
            parts.append(
                "<section class=card><h2>The drop bags</h2>"
                "<p class=lede>{} handover points, so the {} legs of food "
                "go in {} bags. Each bag holds exactly its own legs, so a "
                "lost bag costs only the legs listed against it.</p>".format(
                    len(fuel.carry) - 1, len(fuel.legs), len(fuel.carry))
                + _carry_table_html(fuel) + "</section>"
            )
        elif fuel.carry:
            parts.append(
                "<section class=card><h2>What leaves the start line</h2>"
                "<p class=lede>No drop bags: all {:,.0f} g is on your back "
                "at km 0. The {} legs split up the eating, not the packing. "
                "Crew access is a fact about the race &mdash; {} stations "
                "allow it &mdash; but it is not a handover of your food, so "
                "nothing here assumes one. <code>--drop-bags</code> plans "
                "for one anyway.</p>".format(
                    fuel.total_weight_g, len(fuel.legs),
                    sum(1 for st in stations or [] if st.has(CREW)))
                + _start_line_table_html(fuel) + "</section>"
            )

        if gear is not None:
            parts.append(_card(
                "fig-pack", "The kit, and what it weighs",
                "{:.2f} kg leaves the start: {:,.0f} g of food plus {:,.0f} g "
                "of gear. The line drops as you eat, down to the gear. Worn "
                "({:,.0f} g) and in-hand ({:,.0f} g) items are listed below "
                "but not counted, and <b>fluid is not in it either</b>: with "
                "{} refill points you never carry race-scale water.".format(
                    pack_weight_g(fuel.total_weight_g, gear) / 1000.0,
                    fuel.total_weight_g, gear.pack_g, gear.worn_g,
                    gear.hand_g,
                    sum(1 for st in stations or [] if st.has(FOOD))),
                "<h3>Every item</h3>" + _gear_table_html(gear, live=grid is not None)
                + "<p class=note>This is your list. Nothing here checks it "
                "against the race rules or judges it: the repo weighs kit, it "
                "does not advise on kit.</p>",
            ))


    for field in comparable:
        parts.append(_card(
            "fig-field-{}".format(field.year),
            "Where {} hours would have placed you, {}".format(
                hours_label, field.year),
            "The {} field on the full course: {} finishers, winner {}, "
            "median {}. A {}-hour finish takes {} place of {} and "
            "beats {:.0f}% of them.".format(
                field.year, len(field), _hms(field.winning_hours * 3600),
                _hms(field.median_hours * 3600), hours_label,
                _ordinal(field.placing_for(plan.target_hours)), len(field),
                field.percentile_for(plan.target_hours)),
        ))

    for field in others:
        lede = field.edition.note
        if comparable:
            lede += (
                " Read against this field a {}-hour finish looks like a "
                "{:.0f}th-percentile time; on the full course it is "
                "{:.0f}th.".format(
                    hours_label,
                    field.percentile_for(plan.target_hours),
                    comparable[0].percentile_for(plan.target_hours))
            )
        parts.append(_card(
            "fig-field-{}".format(field.year),
            "{}, shown for completeness and not for comparison".format(
                field.year),
            lede,
        ))

    resampled = route.resample(100.0)
    steep_pct = (
        float(np.sum(resampled.step[1:][np.abs(resampled.gradient[1:]) > 0.40])
              / max(resampled.dist[-1], 1.0) * 100.0)
        if len(resampled.step) > 1 else 0.0
    )
    non_comparable_method = "".join(
        "<dt class=flag>{} was not this course.</dt><dd>{}</dd>".format(
            f.year, escape(f.edition.note or "Not comparable with the full course.")
        )
        for f in others
    )

    parts.append(
        "<section class='card method'><h2>How this was built, and where not "
        "to trust it</h2>"
        "<p class=lede>Every number above comes from a model. This is where "
        "it is weaker than it looks.</p><dl>"

        "<dt class=flag>The pacing coefficients are reverse-engineered, not "
        "published.</dt>"
        "<dd>Jones-Ross is <code>time = distance/flat + ascent/climb + "
        "descent/descent</code>. The published coefficients exist only as an "
        "image online and in the printed guidebook. The values here &mdash; "
        "11 km/h flat, 900 m/h up, 1,800 m/h down &mdash; were backed out of "
        "the guidebook's Tour du Mont Blanc total, and that route's ascent "
        "varies by source.</dd>"

        "<dt>Only the ratios survive calibration; the target sets the "
        "scale.</dt>"
        "<dd>One number is scaled so the plan hits the target exactly. It "
        "came out at {:.3f}: {:.1f} km/h on the flat, {:,.0f} m/h up and "
        "{:,.0f} m/h down. Change the target and all three move together; the "
        "shape of the plan does not.</dd>".format(
            plan.scale, m.flat_kmh, m.climb_mh, m.descent_mh)

        + _fatigue_method(plan)

        + "<dt>Jones-Ross is blind to how a climb is distributed.</dt>"
        "<dd>The same distance and vertical cost the same time however "
        "steep ({:.1f}% of this course is steeper than 40%). The Tobler line "
        "is there so any disagreement stays visible.</dd>".format(steep_pct)

        + non_comparable_method

        + "<dt class=flag>This is moving time.</dt>"
        "<dd>Every stop, from aid stations to kit changes, adds to every "
        "figure here &mdash; including each station ETA, and so every margin "
        "against a cut-off. Elevation is straight from the GPX, neither "
        "barometric nor corrected.</dd>"

        + _fuel_method(fuel, stations,
                       sum(len(g.counts) for g in grid or ())) +

        "</dl></section>"
    )

    advertised_clause = ""
    if advertised_km is not None and advertised_ascent_m is not None:
        advertised_clause = (
            " The organisers advertise {:,.0f} km and {:,.0f} m, {}.".format(
                advertised_km, advertised_ascent_m,
                _advertised_note(route.total_ascent, route.total_ascent_raw,
                                 advertised_ascent_m))
        )
    elif advertised_km is not None:
        advertised_clause = " The organisers advertise {:,.0f} km.".format(
            advertised_km)
    elif advertised_ascent_m is not None:
        advertised_clause = (
            " The organisers advertise {:,.0f} m of ascent, {}.".format(
                advertised_ascent_m,
                _advertised_note(route.total_ascent, route.total_ascent_raw,
                                 advertised_ascent_m))
        )

    parts.append(
        "<footer>Course measured from the supplied GPX: {:.2f} km with "
        "{:,.0f} m of ascent smoothed, against {:,.0f} m raw, topping out at "
        "{:,.0f} m.{} Sunrise and sunset computed for {}.{}{}{}{}</footer>".format(
            route.dist[-1] / 1000.0, route.total_ascent,
            route.total_ascent_raw, summit,
            advertised_clause,
            _coords(float(route.lat[0]), float(route.lon[0])),
            _fatigue_footer(plan),
            " Sodium solved to a {:.0f} to {:.0f} mg/h band.".format(
                *fuel.targets.sodium_band) if fuel else "",
            _weather_footer(weather) if weather is not None else "",
            _check_footer(crosscheck) if crosscheck is not None else "",
        )
    )

    entries = [
        '"{}":{{"light":{},"dark":{}}}'.format(
            div_id, _script_json(light.to_json()), _script_json(night.to_json())
        )
        for div_id, (light, night) in figures.items()
    ]

    return (
        _SHELL
        .replace("{{TITLE}}", "{} - {}-hour pacing plan".format(
            escape(display_title), hours_label))
        .replace("{{CSS}}", _CSS)
        .replace("{{BODY}}", "".join(parts))
        .replace("{{PLOTLY}}", get_plotlyjs())
        .replace("{{FIGS}}", "{" + ",".join(entries) + "}")
        .replace("{{RETUNE}}", retune)
        .replace("{{JS}}", _JS)
    )


def _script_json(text: str) -> str:
    """JSON made safe to sit inside a `<script>` element.

    Names in it come from course files and CSVs, so a `</script>` or `<!--`
    in one must not end or derail the element. `\\u003c` reads as `<` to
    JSON and JavaScript alike, and `<` only ever occurs inside JSON strings.
    """
    return text.replace("<", "\\u003c")


def write_html(path: str | Path, html: str) -> Path:
    """Write the report and return its path."""
    path = Path(path)
    path.write_text(html, encoding="utf-8")
    return path
