"""The packing list as one CSV: what goes in the pack, then what each leg eats.

There are no drop bags, so the whole race's food is one list and it all starts
on your back. The file is written for a spreadsheet and a person, not for the
engine to read back: sections first, then the leg-by-leg breakdown.

The page writes the same text from its own state (`packingText` in the report's
model), and `tests/test_jsmodel.py` holds the two to the same bytes. That is why
every sum here is a count times a product constant, taken in shelf order: the
browser does exactly the same arithmetic, in the same order, and a total
computed any other way could round differently in the last digit.

Race-agnostic: it knows a fuel plan and a kit list and nothing about a course.
"""
from __future__ import annotations

import csv
import io

from .gear import HAND, PACK, WORN, GearList
from .nutrition import FuelPlan

HEADER = (
    "section", "leg", "from", "to", "time", "km", "climb_m", "item",
    "category", "units", "carbs_g", "sodium_mg", "caffeine_mg", "grams",
)

#: Where a gear item is carried, as the section it is listed under.
GEAR_SECTIONS = ((PACK, "pack: gear"), (WORN, "worn"), (HAND, "in hand"))


def hm(seconds: float) -> str:
    """A duration to the minute: 2:05."""
    total = int(round(seconds / 60))
    return "{:d}:{:02d}".format(total // 60, total % 60)


def _f1(x: float) -> str:
    return "{:.1f}".format(x)


def _f0(x: float) -> str:
    return "{:.0f}".format(x)


def _food_row(section, leg_cols, product, n):
    return [section, *leg_cols, product.name, product.category, n,
            _f1(product.carbs_g * n), _f0(product.sodium_mg * n),
            _f0(product.caffeine_mg * n), _f1(product.unit_g * n)]


def _totals(products, counts):
    """Units, carbs, sodium, caffeine and grams, summed in shelf order."""
    units, carbs, sodium, caffeine, grams = 0, 0.0, 0.0, 0.0, 0.0
    for p, n in zip(products, counts):
        units += n
        carbs += p.carbs_g * n
        sodium += p.sodium_mg * n
        caffeine += p.caffeine_mg * n
        grams += p.unit_g * n
    return units, carbs, sodium, caffeine, grams


def _total_cols(t):
    units, carbs, sodium, caffeine, grams = t
    return [units, _f1(carbs), _f0(sodium), _f0(caffeine), _f1(grams)]


def packing_csv(fuel: FuelPlan, gear: GearList | None = None) -> str:
    """The whole packing list, then every leg, as CSV text.

    `gear` is the list as the runner will carry it: anything left behind has
    already been taken out, exactly as the CLI does with a checkpoint's
    `exclude_gear` rows.
    """
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(HEADER)
    blank = ["", "", "", "", "", ""]
    products = fuel.products
    race = [sum(lf.counts[k] for lf in fuel.legs) for k in range(len(products))]

    for p, n in zip(products, race):
        if n:
            w.writerow(_food_row("pack: food", blank, p, n))
    food = _totals(products, race)
    w.writerow(["pack: food", *blank, "All food", "", *_total_cols(food)])

    pack_g = 0.0
    if gear is not None:
        for place, section in GEAR_SECTIONS:
            for item in gear.group(place):
                if place == PACK:
                    pack_g += item.grams
                w.writerow([section, *blank, item.name,
                            "mandatory" if item.mandatory else "optional",
                            1, "", "", "", _f1(item.grams)])
    w.writerow(["pack total", *blank, "On your back at the start", "",
                "", "", "", "", _f1(food[4] + pack_g)])

    for lf in fuel.legs:
        leg = lf.leg
        cols = [leg.index, leg.start_name, leg.end_name,
                hm(leg.end_seconds - leg.start_seconds),
                _f1(leg.distance_km), _f0(leg.ascent)]
        for p, n in zip(products, lf.counts):
            if n:
                w.writerow(_food_row("leg", cols, p, n))
        w.writerow(["leg total", *cols, "Leg {} total".format(leg.index), "",
                    *_total_cols(_totals(products, lf.counts))])
    return out.getvalue()
