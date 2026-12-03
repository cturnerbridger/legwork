"""Every dial position, solved in advance, one leg at a time.

The report's sliders move between answers Python has already computed. That is
the whole design, and it exists because of one asymmetry: the cost function is
full of judgement -- a weight penalty, a gel cap, a monotony cap, a savoury-early
term -- while everything *downstream* of the chosen unit counts is linear.
Carbohydrate, grams, kcal, sodium, caffeine and millilitres are each a count
times a per-unit constant.

So the page is given counts and sums them. It never searches, never estimates and
never evaluates a price, which means there is exactly one implementation of every
judgement in this repo and it is in `nutrition.py`. Porting the solver to
JavaScript was considered and rejected: two solvers is two answers.

Every leg has always been solved on its own, so the grid is per leg: each leg's
credit ticks by its drink-mix ticks, once as the master's cap and once as an
exact count. The page picks one position per leg, independently -- nine dials
and no cross-product. 890 leg-solves on the committed shelf, against the 495 the
whole-race grid did, and cheaper, because an exact count prunes most of the tree
and the cross-leg work is done once.

Fluid is deliberately not in it -- it moves no food. It decides whether the
sachets already being carried dissolve into what you drink, which the page works
out from leg hours and `ml_per_unit` without another solve.

Race-agnostic: the dial ranges are the runner's numbers and the solve is whatever
`solve_leg` does for the course it is handed.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .aidstations import Leg
from .nutrition import (
    FuelPlan,
    FuelTargets,
    LegOverride,
    Product,
    caffeine_bounds,
    solve_leg,
    spike_swallows,
)

#: Carbohydrate credited for food eaten at a station, in 10 g steps. Ten grams is
#: finer than anyone can judge a bowl of pasta to, and the top of the range is a
#: substantial meal -- past 100 g the question stops being fuelling and starts
#: being whether you can run afterwards.
STATION_CARBS_CHOICES = tuple(float(g) for g in range(0, 101, 10))

#: Sachets of drink mix per leg. Four is already two litres of water to dissolve.
DRINK_MIX_CHOICES = tuple(range(0, 5))

#: Fluid intake in ml/h. Not in the grid; see the module docstring.
FLUID_CHOICES = tuple(float(ml) for ml in range(300, 901, 50))


def choices(values, *bases):
    """The dial's ticks, guaranteed to include every position it must reach.

    An off-grid argument adds a tick rather than being rounded to the nearest
    one. A slider that cannot return to the position the report opened at is a
    broken control, and silently moving the runner's stated number is worse than
    an extra tick. `None` is skipped, so a leg's own setting can be passed
    whether or not the runner made one.
    """
    kind = type(next(iter(values)))
    return tuple(sorted(set(values) | {kind(b) for b in bases if b is not None}))


def key(credit: float, mix: int, exact: bool = False) -> str:
    """The string the page builds for one leg's position.

    `x` is the master's cap, followed by every leg you have not set; `=` is an
    exact count, carried by a leg you have. The two differ as keys because they
    differ as answers: at a cap of two leg 2 carries one sachet, and at exactly
    two it carries two.
    """
    return "{:.0f}{}{:.0f}".format(credit, "=" if exact else "x", mix)


@dataclass(frozen=True)
class LegGrid:
    """Every position one leg's dials can take, solved.

    `counts` is keyed by `key()`, one vector per position, aligned with the
    shelf. `targets` is keyed by the credit alone, because the target moves with
    the credit and with nothing else.
    """

    leg_index: int
    station_carbs: tuple[float, ...]
    drink_mix: tuple[int, ...]
    counts: dict[str, tuple[int, ...]]
    targets: dict[str, float]


def solve_grid(
    legs: list[Leg],
    products: list[Product],
    targets: FuelTargets,
    dark: list | None = None,
    overrides: dict[int, LegOverride] | None = None,
) -> tuple[LegGrid, ...]:
    """Solve every position of every leg, including the ones already chosen.

    Each leg's ticks are the module constants plus the master and, when the
    runner set one, that leg's own value -- so a credit of 35 g saved against
    leg 3 adds a tick to leg 3 and to nothing else. A leg that does not start at
    a station has one credit tick, zero: there is nothing to eat on a start
    line, and `solve_leg` already credits only a leg that starts at one.

    Exact keys are solved only when the shelf carries drink mix. Without it an
    exact count is either zero, which is the capped answer, or an error.

    About three seconds on the committed shelf, once, at build time.
    Carry legs are not needed: which station a load is handed over at changes
    no leg's allocation.
    """
    overrides = overrides or {}
    race_seconds = legs[-1].end_seconds if legs else 0.0
    spikes = spike_swallows(legs, dark or [], targets.caffeine_onset_min)
    bounds = caffeine_bounds(products, spikes, targets)
    has_mix = any(p.is_drink_mix for p in products)

    grids = []
    for leg in legs:
        setting = overrides.get(leg.index, LegOverride())
        if leg.start_station is None:
            credits = (0.0,)
        else:
            credits = choices(STATION_CARBS_CHOICES, targets.station_carbs_g,
                              setting.station_carbs_g)
        mixes = choices(DRINK_MIX_CHOICES, targets.drink_mix_per_leg,
                        setting.drink_mix)
        second_half = leg.start_seconds >= race_seconds / 2.0
        caffeine = bounds.get(leg.index, (0.0, 0.0))

        counts: dict[str, tuple[int, ...]] = {}
        leg_targets: dict[str, float] = {}
        for credit in credits:
            for mix in mixes:
                at = replace(targets, station_carbs_g=credit,
                             drink_mix_per_leg=mix)
                capped = solve_leg(leg, products, at, second_half, caffeine)
                counts[key(credit, mix)] = capped.counts
                if has_mix:
                    counts[key(credit, mix, exact=True)] = solve_leg(
                        leg, products, at, second_half, caffeine,
                        drink_mix=mix,
                    ).counts
            # Unrounded, like the leg hours: rounded here and again on the
            # page, 18.47 g became 18.5 and then 19 while Python printed 18.
            leg_targets["{:.0f}".format(credit)] = capped.target_carbs
        grids.append(LegGrid(
            leg_index=leg.index,
            station_carbs=credits,
            drink_mix=mixes,
            counts=counts,
            targets=leg_targets,
        ))
    return tuple(grids)


def payload(grid: tuple[LegGrid, ...], fuel: FuelPlan) -> dict:
    """Everything the page needs, and nothing it does not.

    Counts, the product table's physical columns, the leg hours to divide by,
    the bands and bounds the solver was held to, each leg's grid, and the
    position the page opens at. No prices. The copy for each dial belongs to the
    document, so `report` adds the labels; this module supplies only numbers.
    """
    targets = fuel.targets
    return {
        "dials": [
            {
                "key": "station_carbs_g",
                "values": list(choices(STATION_CARBS_CHOICES,
                                       targets.station_carbs_g)),
                "rest": targets.station_carbs_g,
                "in_grid": True,
            },
            {
                "key": "drink_mix_per_leg",
                "values": list(choices(DRINK_MIX_CHOICES,
                                       targets.drink_mix_per_leg)),
                "rest": targets.drink_mix_per_leg,
                "in_grid": True,
            },
            {
                "key": "fluid_ml_per_hour",
                "values": list(choices(FLUID_CHOICES,
                                       targets.fluid_ml_per_hour)),
                "rest": targets.fluid_ml_per_hour,
                "in_grid": False,
            },
        ],
        "products": [
            {
                "name": p.name,
                "unit_g": p.unit_g,
                "carbs_g": p.carbs_g,
                "kcal": p.kcal,
                "sodium_mg": p.sodium_mg,
                "caffeine_mg": p.caffeine_mg,
                "ml_per_unit": p.ml_per_unit,
                "drink_mix": p.is_drink_mix,
                # A label for the packing list, not a price.
                "category": p.category,
            }
            for p in fuel.products
        ],
        "legs": [
            {
                "index": lf.leg.index,
                "name": lf.leg.end_name,
                "start_name": lf.leg.start_name,
                # Whether the leg starts at a station, so has a credit to set.
                "credit": lf.leg.start_station is not None,
                "hours": lf.leg.hours,
                "start_km": round(lf.leg.start_km, 2),
                "end_km": round(lf.leg.end_km, 2),
                # How long, how far and how much up, for the packing list.
                "seconds": lf.leg.end_seconds - lf.leg.start_seconds,
                "distance_km": lf.leg.distance_km,
                "ascent": lf.leg.ascent,
                # The milligrams the solver held this leg to: a bound, not a
                # price. The page compares nudged counts with it.
                "caffeine": list(lf.caffeine),
                # Where the page opens. `None` is the master, as in Python.
                "set": {
                    "credit": lf.override.station_carbs_g,
                    "mix": lf.override.drink_mix,
                    "nudges": list(lf.override.nudges),
                },
            }
            for lf in fuel.legs
        ],
        # Which products the fuel chart draws, by position in `products` and in
        # trace order. Named here because choosing them is a judgement --
        # `FuelPlan.carb_products` -- and a page that chose for itself picked
        # the electrolyte sachet's single gram and wrote it over the target
        # marks.
        "series": [
            i for i, p in enumerate(fuel.products) if p in fuel.carb_products
        ],
        "bands": {
            "sodium": list(targets.sodium_band),
            "fluid": list(targets.fluid_band),
            "caffeine_cap": targets.caffeine_cap_mg,
        },
        "grids": [
            {
                "station_carbs": list(g.station_carbs),
                "drink_mix": list(g.drink_mix),
                "counts": {k: list(v) for k, v in g.counts.items()},
                "targets": g.targets,
            }
            for g in grid
        ],
    }
