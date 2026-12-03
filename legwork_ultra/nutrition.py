"""What to carry on each leg, and what it weighs.

The engine knows about grams of carbohydrate, grams of pack weight and a cost
function. It does not know what a Hula Hoop is: products load from a CSV, so a
race with a different shopping list is a different file and not a different
program. An `electrolyte` row is the one category the objective treats
differently: its carbohydrate is incidental, so `objective_carbs_g` reports zero
for it while every total still counts the real gram.

Two things about the model are worth stating before the code.

**Everything that is not the carbohydrate target is a penalty, never a bonus.**
A negative per-unit cost would give the solver an unbounded incentive to carry
more of something, and would break the pruning bound that makes an exact search
affordable. "Solids are preferred on climbs" is therefore implemented as a
penalty on gels there, which is the same ordering with a floor under it.

Sodium is solved, within a band. The objective pays for the distance a leg's
rate falls outside 300-800 mg/h and nothing for where it sits inside, so the
term is silent on any leg that was already fine and can never trade
carbohydrate accuracy for a number that was not a problem. The band is generic
guidance and there is still no sweat rate and no humidity here, which is exactly
why it is a band with a flat floor rather than a target to hit.
"""
from __future__ import annotations

import csv
import datetime as dt
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

from .aidstations import Leg
from .pacing import terrain_label

#: Grams of salt to milligrams of sodium. Sodium is 23/58.44 of salt by mass;
#: 400 is the conventional rounding, and the one UK packet labelling assumes.
SALT_TO_SODIUM_MG = 400.0

#: The circadian trough, as local clock times. Alertness is lowest here whatever
#: your pacing, because it is a property of the body's day rather than of the
#: course. Generic sleep-science guidance; nobody in this repo was measured.
CIRCADIAN_LOW = (dt.time(3, 0), dt.time(5, 0))


@dataclass(frozen=True)
class Spike:
    """One deliberate caffeine dose, anchored to the clock.

    `target` is when the peak is wanted and `swallow` is when to take it, the
    two separated by the onset lag. `leg_index` is advisory -- it says which leg
    you are likely to be on -- and is the only part of a spike that inherits the
    stop-free ETA error. **The time is the instruction.**

    `mg` and `units` are what was actually placed, which can be less than asked
    for when the race cap binds and zero when the shelf carries no tablet.
    """

    name: str
    target: dt.datetime
    swallow: dt.datetime
    leg_index: int = 0
    mg: float = 0.0
    units: int = 0


def _circadian_midpoint(
    start: dt.datetime, finish: dt.datetime
) -> dt.datetime | None:
    """Midpoint of the longest overlap between the race and the trough.

    Walks each date the race touches, so a race running past midnight -- or a
    two-night race -- is handled. Returns None when the race never reaches it.
    """
    lo_t, hi_t = CIRCADIAN_LOW
    best: tuple[float, dt.datetime] | None = None
    day = start.date()
    while day <= finish.date():
        lo = max(dt.datetime.combine(day, lo_t), start)
        hi = min(dt.datetime.combine(day, hi_t), finish)
        if lo < hi:
            span = (hi - lo).total_seconds()
            if best is None or span > best[0]:
                best = (span, lo + (hi - lo) / 2)
        day += dt.timedelta(days=1)
    return None if best is None else best[1]


def spike_targets(
    legs: list[Leg],
    dark: list[tuple[dt.datetime, dt.datetime]],
) -> list[tuple[str, dt.datetime]]:
    """When a caffeine peak is wanted, in clock time.

    Two moments: the onset of darkness, where the sleepiness starts, and the
    midpoint of the circadian trough, where it is worst. Both are facts about
    the clock rather than about the course, which is why they are the one thing
    here that does not inherit the stop-free ETA error.

    Degenerate cases are all legal and all silent: a race finishing before dusk
    gets no spikes, a race that never reaches 03:00 gets one, and darkness the
    race *starts* in is not an onset -- there is no moment when the light goes.
    """
    if not dark or not legs or legs[0].start_clock is None or legs[-1].end_clock is None:
        return []
    start, finish = legs[0].start_clock, legs[-1].end_clock

    found = []
    for a, _b in dark:
        if start < a < finish:
            found.append(("dusk", a))
            break

    low = _circadian_midpoint(start, finish)
    if low is not None:
        found.append(("the circadian low", low))
    return found


def _leg_at(legs: list[Leg], when: dt.datetime) -> int:
    """Index of the leg a clock time falls in, or 0 for outside the race."""
    for leg in legs:
        if leg.start_clock is None or leg.end_clock is None:
            continue
        if leg.start_clock <= when < leg.end_clock:
            return leg.index
    return legs[-1].index if legs and when >= legs[-1].end_clock else 0


def spike_swallows(
    legs: list[Leg],
    dark: list[tuple[dt.datetime, dt.datetime]],
    onset_min: float = 45.0,
) -> tuple[Spike, ...]:
    """Targets shifted back by the onset lag, and located on the course.

    Caffeine takes roughly three quarters of an hour to peak, so a tablet
    swallowed at dusk peaks well after it. The lag is an assumption with a name;
    on this course it is also what moves the second spike from leg 9 into leg 8,
    which is the measurement that justifies modelling it at all.

    Two targets landing in one leg merge into a single spike rather than dosing
    the same leg twice, and the merged name says both.
    """
    lag = dt.timedelta(minutes=onset_min)
    spikes: list[Spike] = []
    for name, target in spike_targets(legs, dark):
        swallow = target - lag
        index = _leg_at(legs, swallow)
        if spikes and spikes[-1].leg_index == index:
            spikes[-1] = replace(
                spikes[-1], name="{} and {}".format(spikes[-1].name, name)
            )
            continue
        spikes.append(Spike(name=name, target=target, swallow=swallow,
                            leg_index=index))
    return tuple(spikes)

#: Fluid one drink-mix sachet is sold to be dissolved in, when the product table
#: does not say. A mixing convention rather than a law -- the same sachet goes
#: into 500 ml or 750 ml at the runner's discretion -- which is exactly why it is
#: a default and not a constant in the arithmetic.
DEFAULT_MIX_ML = 500.0

#: Every category the loader will accept. Widened rather than special-cased: a
#: new kind of product is a new member here and a lookup somewhere, never an
#: `if` in the solver.
CATEGORIES = (
    "drink_mix", "gel", "bar", "savoury", "tablet", "electrolyte",
)

#: Categories that arrive as powder and have to go into a bottle. The default
#: `ml_per_unit` comes from this, and so does the concentration guard.
DISSOLVED_CATEGORIES = ("drink_mix", "electrolyte")

#: Categories you can chew while hiking uphill but not while running downhill.
SOLID_CATEGORIES = ("bar", "savoury")

REQUIRED_COLUMNS = (
    "name", "unit_g", "kcal", "carbs_g", "sodium_mg", "caffeine_mg", "category",
)

#: Terrain labels, from `pacing.terrain_label`, that count as climbing or
#: descending for the palatability rules. Named rather than re-derived so the
#: ascent/descent thresholds live in exactly one place; the tests assert these
#: strings are ones `terrain_label` can actually return.
CLIMB_TERRAIN = frozenset({"Sustained climb", "Climb-dominant"})
DESCENT_TERRAIN = frozenset({"Sustained descent", "Descent-dominant"})


@dataclass(frozen=True)
class Product:
    """One thing you can carry, costed per unit as sold.

    A unit is a sachet, bar, gel or packet -- whatever you actually put in a
    pocket. Half a gel is not a plan.

    `ml_per_unit` is the fluid the unit asks to be dissolved in: 500 for a
    typical sachet, zero for anything you do not mix. It is what makes
    concentration computable instead of assumed.
    """

    name: str
    unit_g: float
    kcal: float
    carbs_g: float
    sodium_mg: float
    caffeine_mg: float
    category: str
    ml_per_unit: float = 0.0

    @property
    def carb_density(self) -> float:
        """Grams of carbohydrate per gram carried. The number that decides."""
        return self.carbs_g / self.unit_g

    @property
    def salt_g(self) -> float:
        """Sodium expressed as salt, for reading against a UK packet."""
        return self.sodium_mg / SALT_TO_SODIUM_MG

    @property
    def is_drink_mix(self) -> bool:
        return self.category == "drink_mix"

    @property
    def is_electrolyte(self) -> bool:
        return self.category == "electrolyte"

    @property
    def objective_carbs_g(self) -> float:
        """Carbohydrate the solver is allowed to chase.

        Zero for an electrolyte, whose gram or two of carrier is incidental to
        why anyone carries it. Every total still counts the real number -- this
        is what the objective may aim at, not what you eat.

        Without this, a 1 g sachet on a shelf whose other steps are 16 to 51 g
        is the finest instrument available for closing a carbohydrate gap, and
        the solver uses it as one. Measured: six of nine legs took two to four
        sachets for their grams alone, carrying up to 1,639 mg/h of sodium as a
        side effect nobody asked for.
        """
        return 0.0 if self.is_electrolyte else self.carbs_g

    @property
    def is_solid(self) -> bool:
        return self.category in SOLID_CATEGORIES

    @property
    def has_caffeine(self) -> bool:
        return self.caffeine_mg > 0


def load_products(path: str | Path) -> list[Product]:
    """Read a product table.

    Raises:
        ValueError: If the file is empty, a required column is missing, a number
            will not parse, a unit weighs nothing, a mix volume is negative, or a
            category is not one of `CATEGORIES`. Each names the file and what was
            wrong with it -- the failure mode to avoid is a KeyError from
            somewhere inside a parser.
    """
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
        header = tuple(rows[0]) if rows else ()

    if not rows:
        raise ValueError(f"{path.name} contains no products")

    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
        raise ValueError(
            f"{path.name} is missing required column(s): {', '.join(missing)}"
        )

    products = []
    for n, row in enumerate(rows, start=2):
        name = (row["name"] or "").strip()
        if not name:
            raise ValueError(f"{path.name} line {n}: product has no name")

        numbers = {}
        for column in ("unit_g", "kcal", "carbs_g", "sodium_mg", "caffeine_mg"):
            try:
                numbers[column] = float(row[column])
            except (TypeError, ValueError):
                raise ValueError(
                    f"{path.name} line {n}: {column} is not a number "
                    f"({row[column]!r})"
                ) from None
            if numbers[column] < 0:
                raise ValueError(
                    f"{path.name} line {n}: {column} is negative"
                )

        if numbers["unit_g"] <= 0:
            raise ValueError(f"{path.name} line {n}: unit_g must be positive")

        category = (row["category"] or "").strip()
        if category not in CATEGORIES:
            raise ValueError(
                f"{path.name} line {n}: category {category!r} is not one of "
                f"{', '.join(CATEGORIES)}"
            )

        raw_ml = row.get("ml_per_unit")
        default_ml = (
            DEFAULT_MIX_ML if category in DISSOLVED_CATEGORIES else 0.0
        )
        if raw_ml is None or not str(raw_ml).strip():
            ml_per_unit = default_ml
        else:
            try:
                ml_per_unit = float(raw_ml)
            except (TypeError, ValueError):
                raise ValueError(
                    f"{path.name} line {n}: ml_per_unit is not a number "
                    f"({raw_ml!r})"
                ) from None
            if ml_per_unit < 0:
                raise ValueError(
                    f"{path.name} line {n}: ml_per_unit is negative"
                )

        products.append(Product(
            name=name, category=category, ml_per_unit=ml_per_unit, **numbers
        ))

    return products


@dataclass(frozen=True)
class FuelTargets:
    """The plan's inputs. Every one of them is chosen, not fitted.

    Attributes:
        carbs_per_hour: Intake rate to plan for. The runner's decision; nothing
            here validates gut tolerance.
        station_carbs_g: Carbohydrate assumed eaten at each food station, taken
            off the target of the leg that *starts* there. Unverifiable by
            construction -- the race has published no catering -- which is why
            it is a dial rather than a constant: a slider exposes the
            assumption and hands you the consequence in grams. Defaults to
            zero, so a plan that assumes nothing is the plan you get.
        fluid_ml_per_hour: Fluid to plan for, in millilitres per hour of moving
            time. It affects no allocation: it exists to turn the sachet count
            into a concentration, which is the derived quantity that does real
            work. A plan can be correct in carbohydrate and ruinous in the gut.
        fluid_band: Guidance range in ml/h, reported and flagged, never solved.
            Generic, exactly like `sodium_band`: there is no sweat rate and no
            weather in this repo, so a correct answer is not available here.
        drink_mix_per_leg: Units of drink mix per leg. A carbohydrate ratio, not
            a water constraint: the fluid it asks for is `Product.ml_per_unit`
            and the fluid you plan to drink is `fluid_ml_per_hour`, and keeping
            them apart is what lets one sachet dissolve into 500 ml or 750 ml.
            It is what stops the solver filling the pack with the densest
            product and calling it a plan.
        caffeine_cap_mg: Race total. A ceiling, not a target -- the plan comes
            in well under it because a spike is a dose and there are two.
        caffeine_spike_mg: Milligrams wanted at each spike, rounded to whole
            units of whatever the shelf offers. 100 mg is two 50 mg tablets;
            200 mg for the race against the 400 mg cap.
        caffeine_onset_min: Minutes from swallowing to peak. An assumption with
            a name. It is also load-bearing: on this course it moves the second
            spike out of leg 9 and into leg 8, where you can take it before the
            trough rather than during it.
        sodium_band: Guidance range in mg/h, reported and flagged, never solved.
            Individual sweat sodium varies several-fold and none of it is
            measured here.
        weight_penalty: Grams of carbohydrate error considered equivalent to one
            gram of pack weight. At 0.004, missing the target by 4 g costs about
            what a kilogram of pack costs: accuracy dominates and weight only
            breaks ties. Tunable, not derived.
        max_gels_per_leg: Gels beyond this are penalised. Sweet fatigue is real
            and gels are the easiest thing for the solver to over-use.
        max_same_product_per_leg: Units of any one product beyond this are
            penalised. The design specified only the gel cap; on this product
            set that turned out to leave the worst monotony unpriced. With the
            gel rule alone, leg 1 came back as eight Clif Bars and one sachet --
            a 0.6 g better carbohydrate fit than a mixed allocation, which the
            gel-on-climb and savoury-early penalties then made sure of. Eight
            68 g bars in four and a half hours is not a plan anyone would
            follow, so over-concentration is priced per product as well as per
            category.
    """

    carbs_per_hour: float = 75.0
    station_carbs_g: float = 0.0
    fluid_ml_per_hour: float = 500.0
    fluid_band: tuple[float, float] = (400.0, 800.0)
    drink_mix_per_leg: int = 2
    caffeine_cap_mg: float = 400.0
    caffeine_spike_mg: float = 100.0
    caffeine_onset_min: float = 45.0
    sodium_band: tuple[float, float] = (300.0, 800.0)
    #: Cost per milligram-per-hour of distance outside `sodium_band`. A
    #: constant rather than a dial, because the reachable answers are not a
    #: continuum: linear scalarisation can only ever select vertices of the
    #: lower convex hull, and this shelf has **five** of them, with breakpoints
    #: at 0.0002, 0.0005, 0.0011 and 0.003. A slider over that is four
    #: invisible cliffs and a lot of dead travel, which is a broken control.
    #: 0.05 sits clear of the last breakpoint, where the plan has stopped
    #: changing.
    sodium_penalty: float = 0.05
    weight_penalty: float = 0.004
    #: Cost per unit allocated, of any product. The price of "one package
    #: rather than two", charged from the other side: there is no term that
    #: rewards a combined product, because a bonus would let the solver buy a
    #: worse carbohydrate fit with a virtue. A product that does two jobs wins
    #: by needing fewer wrappers.
    #:
    #: 0.25 is chosen for subordination, not for its own sake. Swept against
    #: the committed shelf: 0.1 and 0.25 both take 60 units to 56 with every
    #: leg inside the band, 0.5 drops a leg back out to save four more, and 1.0
    #: costs 13 g of carbohydrate fit. Anything that can outvote the band is
    #: too expensive.
    handling_penalty: float = 0.25
    max_gels_per_leg: int = 4
    max_same_product_per_leg: int = 4

    #: Tie-break penalties, in grams-of-carbohydrate-equivalent per unit. All
    #: are assumptions, all are far below the cost of missing the target by one
    #: unit of anything, and all are non-negative -- see the module docstring.
    gel_excess_penalty: float = 1.5
    same_product_excess_penalty: float = 1.5
    gel_on_climb_penalty: float = 0.25
    solid_on_descent_penalty: float = 0.5
    savoury_early_penalty: float = 0.3


@dataclass(frozen=True)
class LegOverride:
    """What the runner set on one leg, over the race-wide masters.

    `None` means *use the master*. `drink_mix` is a count, named so that it
    cannot be read as the cap `FuelTargets.drink_mix_per_leg` is: a leg you set
    carries exactly that many drink-mix units and the solver fills the rest of
    its target around them. `nudges` is aligned with the shelf, like
    `LegFuel.counts`, and is applied after the solve -- it edits an allocation
    rather than asking for a different one, so the target does not move and the
    miss says what the edit cost.
    """

    station_carbs_g: float | None = None
    drink_mix: int | None = None
    nudges: tuple[int, ...] = ()

    @property
    def pinned(self) -> bool:
        """Whether either dial is set on this leg, so a master move skips it."""
        return self.station_carbs_g is not None or self.drink_mix is not None


@dataclass(frozen=True)
class LegFuel:
    """What to carry across one leg, and what it came to."""

    leg: Leg
    products: tuple[Product, ...]
    counts: tuple[int, ...]
    target_carbs: float
    station_credit_g: float = 0.0
    fluid_ml_per_hour: float = 0.0
    #: The caffeine floor and ceiling the leg was solved against, in mg. Kept
    #: so the flag reads the same two numbers the solver was held to.
    caffeine: tuple[float, float] = (0.0, 0.0)
    #: The runner's settings for this leg, as given.
    override: LegOverride = LegOverride()
    #: The nudges that actually landed, after clamping at zero. Not a boolean:
    #: the delta is what lets the page say "1 fewer gel" rather than "edited".
    nudges: tuple[int, ...] = ()

    def _sum(self, attr: str) -> float:
        return sum(
            getattr(p, attr) * n for p, n in zip(self.products, self.counts)
        )

    @property
    def carbs(self) -> float:
        return self._sum("carbs_g")

    @property
    def kcal(self) -> float:
        return self._sum("kcal")

    @property
    def sodium_mg(self) -> float:
        return self._sum("sodium_mg")

    @property
    def caffeine_mg(self) -> float:
        return self._sum("caffeine_mg")

    @property
    def weight_g(self) -> float:
        return self._sum("unit_g")

    @property
    def units(self) -> int:
        return sum(self.counts)

    @property
    def miss(self) -> float:
        """Carbohydrate over (positive) or under (negative) the target."""
        return self.carbs - self.target_carbs

    @property
    def carbs_per_hour(self) -> float:
        return self.carbs / self.leg.hours if self.leg.hours > 0 else 0.0

    @property
    def sodium_mg_per_hour(self) -> float:
        return self.sodium_mg / self.leg.hours if self.leg.hours > 0 else 0.0

    @property
    def fluid_ml(self) -> float:
        """Fluid this leg plans to drink, at the target rate."""
        return self.fluid_ml_per_hour * self.leg.hours

    @property
    def mix_units(self) -> int:
        """Units that have to be dissolved in something.

        Defined by `ml_per_unit` rather than by category, because the question
        the concentration flag asks is whether the powders in the pack go into
        what you drink, and an electrolyte sachet needs water exactly as a
        carbohydrate one does. On a shelf where only the drink mix asks for
        water this is the same set it has always been.
        """
        return sum(
            n for p, n in zip(self.products, self.counts) if p.ml_per_unit > 0
        )

    @property
    def mix_ml(self) -> float:
        """Fluid the units in this leg ask to be dissolved in."""
        return self._sum("ml_per_unit")

    @property
    def ml_per_mix_unit(self) -> float | None:
        """Fluid available per sachet, or None when the leg carries none."""
        if not self.mix_units:
            return None
        return self.fluid_ml / self.mix_units

    @property
    def concentration_flag(self) -> str:
        """"strong" when the sachets ask for more fluid than the leg drinks.

        One direction only. Dilute is not a problem -- you drink plain water
        alongside -- and on this course at 500 ml/h four legs come out dilute,
        so flagging both ways would fire on most of the race and mean nothing.
        """
        if self.mix_units and self.mix_ml > self.fluid_ml:
            return "strong"
        return ""

    @property
    def items(self) -> list[tuple[Product, int]]:
        """The non-zero allocation, heaviest contribution first."""
        chosen = [
            (p, n) for p, n in zip(self.products, self.counts) if n > 0
        ]
        return sorted(chosen, key=lambda pn: -pn[0].carbs_g * pn[1])

    def sodium_flag(self, band: tuple[float, float]) -> str:
        """"low", "high" or "" against a guidance band in mg/h."""
        if self.leg.hours <= 0:
            return ""
        rate = self.sodium_mg_per_hour
        if rate < band[0]:
            return "low"
        if rate > band[1]:
            return "high"
        return ""

    @property
    def caffeine_flag(self) -> str:
        """Words for caffeine a nudge moved, or "" when it sits in bounds.

        The solver always lands inside the bounds, so on an un-nudged leg this
        is empty; it exists for the edit that answers to neither. "Over" is
        measured from the floor, not the ceiling, because the floor is the dose
        the clock asked for and the ceiling is only the solver's slack.
        """
        floor, ceiling = self.caffeine
        mg = self.caffeine_mg
        if floor <= 0:
            if mg > 1e-9:
                return "{:.0f} mg off the clock".format(mg)
            return ""
        if mg < floor - 1e-9:
            return "{:.0f} mg short of the spike".format(floor - mg)
        if mg > ceiling + 1e-9:
            return "{:.0f} mg over the spike".format(mg - floor)
        return ""

    @property
    def nudge_words(self) -> str:
        """The applied nudges in words: "1 fewer High5 Energy Gel"."""
        return ", ".join(
            "{} {} {}".format(abs(d), "more" if d > 0 else "fewer", p.name)
            for p, d in zip(self.products, self.nudges)
            if d
        )


@dataclass(frozen=True)
class CarryLoad:
    """Everything for one drop-bag leg, summed over the legs inside it."""

    leg: Leg
    products: tuple[Product, ...]
    counts: tuple[int, ...]
    covers: tuple[int, ...]

    @property
    def weight_g(self) -> float:
        return sum(p.unit_g * n for p, n in zip(self.products, self.counts))

    @property
    def carbs(self) -> float:
        return sum(p.carbs_g * n for p, n in zip(self.products, self.counts))

    @property
    def units(self) -> int:
        return sum(self.counts)

    @property
    def items(self) -> list[tuple[Product, int]]:
        return [(p, n) for p, n in zip(self.products, self.counts) if n > 0]


@dataclass(frozen=True)
class FuelPlan:
    """The whole race: one allocation per leg, plus the pack lists."""

    legs: tuple[LegFuel, ...]
    products: tuple[Product, ...]
    targets: FuelTargets
    carry: tuple[CarryLoad, ...] = field(default_factory=tuple)
    spikes: tuple[Spike, ...] = ()

    @property
    def total_carbs(self) -> float:
        return sum(leg.carbs for leg in self.legs)

    @property
    def total_target_carbs(self) -> float:
        return sum(leg.target_carbs for leg in self.legs)

    @property
    def total_weight_g(self) -> float:
        return sum(leg.weight_g for leg in self.legs)

    @property
    def total_kcal(self) -> float:
        return sum(leg.kcal for leg in self.legs)

    @property
    def total_caffeine_mg(self) -> float:
        return sum(leg.caffeine_mg for leg in self.legs)

    @property
    def total_sodium_mg(self) -> float:
        return sum(leg.sodium_mg for leg in self.legs)

    @property
    def total_units(self) -> int:
        return sum(leg.units for leg in self.legs)

    @property
    def hours(self) -> float:
        return sum(leg.leg.hours for leg in self.legs)

    @property
    def mean_sodium_mg_per_hour(self) -> float:
        return self.total_sodium_mg / self.hours if self.hours > 0 else 0.0

    @property
    def flagged_legs(self) -> list[LegFuel]:
        """Legs outside the sodium guidance band."""
        band = self.targets.sodium_band
        return [leg for leg in self.legs if leg.sodium_flag(band)]

    @property
    def carb_products(self) -> tuple[Product, ...]:
        """The products worth a series in the stacked chart.

        `objective_carbs_g`, not `carbs_g`: an electrolyte's gram is real but
        it is not a bar anyone can see, and `theme.categorical` raises on a
        sixth slot rather than inventing a hue.
        """
        return tuple(p for p in self.products if p.objective_carbs_g > 0)

    @property
    def total_fluid_ml(self) -> float:
        return sum(leg.fluid_ml for leg in self.legs)

    @property
    def concentrated_legs(self) -> list[LegFuel]:
        """Legs whose sachets ask for more fluid than the leg plans to drink."""
        return [leg for leg in self.legs if leg.concentration_flag]

    def caffeine_cap_flag(self) -> str:
        """Words when nudges took the race total above the cap, else ""."""
        total, cap = self.total_caffeine_mg, self.targets.caffeine_cap_mg
        if total > cap + 1e-9:
            return "{:.0f} mg, above the {:.0f} mg cap".format(total, cap)
        return ""

    def fluid_flag(self) -> str:
        """"low", "high" or "" for the planned rate against the band."""
        low, high = self.targets.fluid_band
        rate = self.targets.fluid_ml_per_hour
        if rate < low:
            return "low"
        if rate > high:
            return "high"
        return ""

    def counts_for(self, product: Product) -> list[int]:
        """Per-leg counts of one product, for a stacked bar."""
        i = self.products.index(product)
        return [leg.counts[i] for leg in self.legs]


def _unit_penalty(
    product: Product, targets: FuelTargets, terrain: str, second_half: bool
) -> float:
    """Per-unit palatability cost for one product on one leg.

    Preferences are expressed as penalties on the disfavoured option rather than
    credits for the favoured one, so no term can ever pay the solver to carry
    more. See the module docstring.
    """
    penalty = 0.0
    if product.category == "gel" and terrain in CLIMB_TERRAIN:
        penalty += targets.gel_on_climb_penalty
    if product.is_solid and terrain in DESCENT_TERRAIN:
        penalty += targets.solid_on_descent_penalty
    if product.category == "savoury" and not second_half:
        penalty += targets.savoury_early_penalty
    return penalty


def _band_cost(sodium_mg: float, hours: float, targets: FuelTargets) -> float:
    """Distance outside the guidance band, priced.

    One-sided at each end and flat between them, so a leg already inside pays
    nothing and the term can never buy a better sodium number with a worse
    carbohydrate fit on a leg that had no problem. A leg with no hours has no
    rate, so there is nothing to be outside of.
    """
    if hours <= 0:
        return 0.0
    low, high = targets.sodium_band
    rate = sodium_mg / hours
    return targets.sodium_penalty * (
        max(0.0, low - rate) + max(0.0, rate - high)
    )


def _handling_cost(units: int, targets: FuelTargets) -> float:
    """What it costs to open `units` things, regardless of what is in them."""
    return targets.handling_penalty * units



def _unit_bounds(
    products: list[Product],
    targets: FuelTargets,
    target_carbs: float,
    sodium_ceiling: float,
    caffeine_ceiling: float,
    drink_mix: int | None = None,
) -> list[int]:
    """The most of each product the search will consider on one leg.

    A bound is safe only if no optimal allocation could exceed it, so each
    product takes its cap from the one demand that is its reason for being
    carried and never from a demand it merely happens to serve. Carbohydrate
    where it has some in the objective: past the target by more than a unit,
    dropping one strictly improves the fit. Failing that, sodium: past the top
    of the guidance band another unit can only add cost. Failing that, nothing,
    which is how a zero-carbohydrate tablet came to be bounded at zero without
    a rule saying so.

    Caffeine is the exception that is added rather than substituted, because it
    is the one demand with a *floor*. A product asked to reach a caffeine floor
    may need more units than its carbohydrate alone would justify, and a cap
    below that would make the leg infeasible and hand back an empty pack.

    `drink_mix_per_leg` is a constraint of the model rather than a search
    bound -- it is how much water you can carry -- so it applies on top of
    whatever the demands worked out.

    An exact `drink_mix` count is the second demand with a floor, and it takes
    the caffeine rule one step further: it *replaces* the demand cap rather
    than raising it. A leg told to carry four sachets carries four, even where
    its carbohydrate would have stopped at two, and the master cap does not
    apply to it at all.
    """
    bounds = []
    for product in products:
        cap = 0
        if product.objective_carbs_g > 0:
            cap = math.ceil(target_carbs / product.objective_carbs_g) + 1
        elif product.sodium_mg > 0 and sodium_ceiling > 0:
            cap = math.ceil(sodium_ceiling / product.sodium_mg) + 1
        if product.caffeine_mg > 0 and caffeine_ceiling > 0:
            cap = max(cap, math.ceil(caffeine_ceiling / product.caffeine_mg) + 1)
        if product.is_drink_mix:
            if drink_mix is None:
                cap = min(cap, targets.drink_mix_per_leg)
            else:
                cap = drink_mix
        bounds.append(max(0, cap))
    return bounds


def solve_leg(
    leg: Leg,
    products: list[Product],
    targets: FuelTargets,
    second_half: bool = False,
    caffeine: tuple[float, float] = (0.0, 0.0),
    drink_mix: int | None = None,
) -> LegFuel:
    """Best allocation for one leg, by exhaustive search over a bounded grid.

    Exact rather than heuristic: the grid is small enough to enumerate, and
    depth-first search with an admissible bound visits only a few thousand of
    its points. The bound is that every term except the carbohydrate miss is
    non-negative, so once the carbohydrate already carried overshoots the target
    by more than the best cost so far, no deeper node can win.

    Args:
        leg: The stretch to fuel.
        products: What is available.
        targets: The plan's parameters.
        second_half: Whether the leg starts in the second half of the race.
        caffeine: Floor and ceiling in milligrams for this leg, from
            `caffeine_bounds`. The default forbids it, which is correct on
            every leg the clock did not name.
        drink_mix: Exact drink-mix units for this leg, summed over every
            drink-mix product on the shelf, or None to apply the master cap
            `targets.drink_mix_per_leg`. The same shape as caffeine: a leaf
            that misses the count is rejected, never priced, and a running
            total prunes from above.
    """
    gross = max(0.0, targets.carbs_per_hour * leg.hours)
    # The credit lands on the leg that *starts* at a station: you eat at the
    # table and it carries you onward. The opening leg therefore pays in full,
    # which is correct -- there is nothing to eat on the start line.
    credit = min(
        targets.station_carbs_g if leg.start_station is not None else 0.0,
        gross,
    )
    target = gross - credit
    terrain = terrain_label(leg.ascent, leg.descent)

    order = sorted(
        range(len(products)), key=lambda i: -products[i].objective_carbs_g
    )
    unit_cost = [
        targets.weight_penalty * products[i].unit_g
        + targets.handling_penalty
        + _unit_penalty(products[i], targets, terrain, second_half)
        for i in range(len(products))
    ]

    caffeine_floor, caffeine_ceiling = caffeine
    sodium_ceiling = targets.sodium_band[1] * max(0.0, leg.hours)
    bounds = _unit_bounds(
        products, targets, target, sodium_ceiling, caffeine_ceiling,
        drink_mix=drink_mix,
    )
    # Drink-mix units still reachable from each depth onwards. With it a
    # branch that can no longer make the count is skipped at the node rather
    # than searched to every leaf and rejected there -- which on this shelf is
    # most of the tree, and why an exact solve is cheaper than a capped one.
    mix_room = [0] * (len(order) + 1)
    carbs_room = [0.0] * (len(order) + 1)
    caff_room = [0.0] * (len(order) + 1)
    for depth in range(len(order) - 1, -1, -1):
        i = order[depth]
        mix_room[depth] = mix_room[depth + 1] + (
            bounds[i] if products[i].is_drink_mix else 0
        )
        carbs_room[depth] = carbs_room[depth + 1] + bounds[i] * products[i].objective_carbs_g
        caff_room[depth] = caff_room[depth + 1] + bounds[i] * products[i].caffeine_mg

    def _evaluate(cnt: list[int] | tuple[int, ...]) -> float:
        carbs = sum(cnt[k] * products[k].objective_carbs_g for k in range(len(products)))
        cost = sum(cnt[k] * unit_cost[k] for k in range(len(products)))
        sodium = sum(cnt[k] * products[k].sodium_mg for k in range(len(products)))
        gels = sum(cnt[k] for k in range(len(products)) if products[k].category == "gel")
        excess = sum(max(0, n - targets.max_same_product_per_leg) for n in cnt)
        return (
            abs(carbs - target)
            + cost
            + _band_cost(sodium, leg.hours, targets)
            + max(0, gels - targets.max_gels_per_leg) * targets.gel_excess_penalty
            + excess * targets.same_product_excess_penalty
        )

    def _seed_feasible() -> tuple[tuple[int, ...], float] | None:
        seed = [0] * len(products)
        if drink_mix is not None:
            rem_mix = drink_mix
            mix_idxs = sorted(
                (i for i in order if products[i].is_drink_mix),
                key=lambda k: unit_cost[k],
            )
            for idx in mix_idxs:
                take = min(rem_mix, bounds[idx])
                seed[idx] += take
                rem_mix -= take
            if rem_mix != 0:
                return None

        cur_caff = sum(seed[k] * products[k].caffeine_mg for k in range(len(products)))
        if cur_caff < caffeine_floor - 1e-9:
            caff_idxs = sorted(
                (i for i in order if products[i].caffeine_mg > 0),
                key=lambda k: (products[k].is_drink_mix, unit_cost[k] / max(products[k].caffeine_mg, 1e-9)),
            )
            for idx in caff_idxs:
                if products[idx].is_drink_mix and drink_mix is not None:
                    continue
                while seed[idx] < bounds[idx] and cur_caff < caffeine_floor - 1e-9:
                    if cur_caff + products[idx].caffeine_mg > caffeine_ceiling + 1e-9:
                        break
                    seed[idx] += 1
                    cur_caff += products[idx].caffeine_mg
        if cur_caff < caffeine_floor - 1e-9 or cur_caff > caffeine_ceiling + 1e-9:
            return None

        cur_carbs = sum(seed[k] * products[k].objective_carbs_g for k in range(len(products)))
        carb_idxs = sorted(
            (i for i in order if products[i].objective_carbs_g > 0),
            key=lambda k: (
                unit_cost[k] / max(products[k].objective_carbs_g, 1e-9)
            ),
        )
        while cur_carbs < target:
            progressed = False
            for idx in carb_idxs:
                if products[idx].is_drink_mix and drink_mix is not None:
                    continue
                if seed[idx] >= bounds[idx]:
                    continue
                if cur_caff + products[idx].caffeine_mg > caffeine_ceiling + 1e-9:
                    continue
                cand_carbs = cur_carbs + products[idx].objective_carbs_g
                if abs(cand_carbs - target) + unit_cost[idx] < abs(cur_carbs - target):
                    seed[idx] += 1
                    cur_carbs = cand_carbs
                    cur_caff += products[idx].caffeine_mg
                    progressed = True
                    break
            if not progressed:
                break

        if leg.hours > 0:
            cur_sod = sum(seed[k] * products[k].sodium_mg for k in range(len(products)))
            sod_target = targets.sodium_band[0] * leg.hours
            elec_idxs = [
                i for i in order
                if products[i].is_electrolyte and products[i].sodium_mg > 0
            ]
            while cur_sod < sod_target:
                progressed = False
                for idx in elec_idxs:
                    if products[idx].is_drink_mix and drink_mix is not None:
                        continue
                    if seed[idx] >= bounds[idx]:
                        continue
                    if cur_caff + products[idx].caffeine_mg > caffeine_ceiling + 1e-9:
                        continue
                    seed[idx] += 1
                    cur_sod += products[idx].sodium_mg
                    cur_caff += products[idx].caffeine_mg
                    progressed = True
                    break
                if not progressed:
                    break

        return tuple(seed), _evaluate(seed)

    counts = [0] * len(products)
    seeded = _seed_feasible()
    if seeded is not None:
        best_counts, best_cost = seeded
        seeded_tie = True
    else:
        best_counts = tuple(counts)
        best_cost = math.inf
        seeded_tie = False

    def search(
        depth: int,
        carbs: float,
        cost: float,
        gels: int,
        sodium: float,
        caff: float,
        mix: int,
        same_excess: int,
    ) -> None:
        nonlocal best_cost, best_counts, seeded_tie

        if depth == len(order):
            if drink_mix is not None and mix != drink_mix:
                return
            if caff < caffeine_floor - 1e-9:
                # The clock asked for a dose and this allocation does not
                # deliver one. Not a cost: a leg that misses the spike is not
                # a cheaper plan, it is a different plan.
                return
            total = (
                abs(carbs - target)
                + cost
                + _band_cost(sodium, leg.hours, targets)
                + max(0, gels - targets.max_gels_per_leg)
                * targets.gel_excess_penalty
                + same_excess * targets.same_product_excess_penalty
            )
            r_total, r_best = round(total, 6), round(best_cost, 6)
            if r_total < r_best or (seeded_tie and r_total == r_best):
                best_cost, best_counts, seeded_tie = total, tuple(counts), False
            return

        i = order[depth]
        product = products[i]
        for n in range(bounds[i] + 1):
            added_carbs = carbs + n * product.objective_carbs_g
            added_cost = cost + n * unit_cost[i]
            added_sodium = sodium + n * product.sodium_mg
            added_caff = caff + n * product.caffeine_mg
            added_mix = mix + (n if product.is_drink_mix else 0)
            added_gels = gels + (n if product.category == "gel" else 0)
            added_excess = same_excess + max(
                0, n - targets.max_same_product_per_leg
            )

            lb_fixed = (
                added_cost
                + added_excess * targets.same_product_excess_penalty
                + max(0, added_gels - targets.max_gels_per_leg)
                * targets.gel_excess_penalty
                + (
                    targets.sodium_penalty
                    * max(0.0, added_sodium / leg.hours - targets.sodium_band[1])
                    if leg.hours > 0
                    else 0.0
                )
            )

            # Admissible pruning with 1e-6 slack so ties at round(total, 6) are
            # never discarded.
            if lb_fixed > best_cost + 1e-6:
                break
            if lb_fixed + max(0.0, added_carbs - target) > best_cost + 1e-6:
                break
            if added_caff > caffeine_ceiling + 1e-9:
                break
            if added_caff + caff_room[depth + 1] < caffeine_floor - 1e-9:
                continue
            if (
                lb_fixed + max(0.0, target - (added_carbs + carbs_room[depth + 1]))
                > best_cost + 1e-6
            ):
                continue
            if drink_mix is not None:
                if added_mix > drink_mix:
                    break
                if added_mix + mix_room[depth + 1] < drink_mix:
                    continue

            counts[i] = n
            search(
                depth + 1,
                added_carbs,
                added_cost,
                added_gels,
                added_sodium,
                added_caff,
                added_mix,
                added_excess,
            )
            counts[i] = 0

    search(0, 0.0, 0.0, 0, 0.0, 0.0, 0, 0)

    return LegFuel(
        leg=leg,
        products=tuple(products),
        counts=best_counts,
        target_carbs=target,
        station_credit_g=credit,
        fluid_ml_per_hour=targets.fluid_ml_per_hour,
        caffeine=caffeine,
    )


def caffeine_bounds(
    products: list[Product],
    spikes: tuple[Spike, ...],
    targets: FuelTargets,
) -> dict[int, tuple[float, float]]:
    """Per-leg caffeine floors and ceilings, in milligrams.

    Milligrams rather than units, which is the whole reason this replaced a
    per-leg unit cap: units cannot compare a 50 mg tablet with a 30 mg gel, and
    a shelf is free to carry either.

    The floor is what the clock asks for. The ceiling is the floor plus one
    milligram less than the largest caffeine unit on the shelf -- wide enough
    for the solver to reach the floor with whatever combination the shelf
    offers, narrow enough that it can never buy a spare dose. A shelf whose
    smallest step is coarser than the gap simply overshoots the floor by less
    than one unit, which is the best any whole-unit plan can do.

    Dosed from the last spike backwards, so where the race cap binds the
    milligrams that survive are the ones nearest the circadian low. The old
    reverse solve got that ordering as a side effect of its search; here it is
    the statement of an assumption.

    Legs with no spike are absent, and `solve_leg` reads absent as (0, 0): no
    caffeine at all, which is what the design asks for everywhere except the
    two anchors. A shelf with no caffeine on it returns nothing, and the spikes
    are still found and still reported with zero against them.
    """
    carried = [p.caffeine_mg for p in products if p.has_caffeine]
    if not carried:
        return {}
    width = max(0.0, max(carried) - 1.0)

    budget = targets.caffeine_cap_mg
    floors: dict[int, float] = {}
    for spike in reversed(spikes):
        want = min(targets.caffeine_spike_mg, max(0.0, budget))
        if want <= 0:
            continue
        floors[spike.leg_index] = floors.get(spike.leg_index, 0.0) + want
        budget -= want

    return {index: (floor, floor + width) for index, floor in floors.items()}


def _realise_spikes(
    solved: list[LegFuel], spikes: tuple[Spike, ...]
) -> tuple[Spike, ...]:
    """Read back what each spike actually got.

    The bounds told the solver what to hit; this reports what it hit. Two
    spikes landing in one leg split it evenly, because as far as the pack is
    concerned they are the same swallow.
    """
    by_index = {lf.leg.index: lf for lf in solved}
    out = []
    for spike in spikes:
        leg = by_index.get(spike.leg_index)
        if leg is None:
            out.append(spike)
            continue
        share = sum(1 for s in spikes if s.leg_index == spike.leg_index)
        units = sum(
            n for p, n in zip(leg.products, leg.counts) if p.has_caffeine
        )
        out.append(replace(
            spike,
            units=round(units / share),
            mg=leg.caffeine_mg / share,
        ))
    return tuple(out)


def build_fuel_plan(
    legs: list[Leg],
    products: list[Product],
    targets: FuelTargets | None = None,
    carry_legs: list[Leg] | None = None,
    dark: list[tuple[dt.datetime, dt.datetime]] | None = None,
    overrides: dict[int, LegOverride] | None = None,
) -> FuelPlan:
    """Fuel every leg, place the caffeine spikes, then roll up the pack lists.

    Carbohydrate and caffeine are solved together now, not in that order: the
    clock names the leg each spike falls in, `caffeine_bounds` turns that into
    a floor and a ceiling in milligrams, and the one solver hits both. Nothing
    is added to a finished allocation. `dark` is the darkness-interval list
    from `solar.darkness_intervals`; without it there are no spikes, which is
    the right answer for a plan with no clock behind it.

    `overrides` is the runner's per-leg settings, keyed by `Leg.index`. An
    absent key and an all-`None` value mean the same thing, so an empty map is
    exactly the plan with no map. The order is solve, then nudge, then read
    back the spikes: the swallow card reads the nudged legs, so it never
    promises a tablet the runner took out.

    Raises:
        ValueError: on an override for a leg that does not exist, a nudge
            tuple that does not match the shelf, a nudge on a drink-mix
            product, a negative drink-mix count, or a drink-mix count on a
            shelf that carries no drink mix. The last would otherwise solve to
            an empty pack without a word.
    """
    if targets is None:
        targets = FuelTargets()
    overrides = overrides or {}
    _check_overrides(overrides, legs, products)

    race_seconds = legs[-1].end_seconds if legs else 0.0
    spikes = spike_swallows(legs, dark or [], targets.caffeine_onset_min)
    bounds = caffeine_bounds(products, spikes, targets)

    solved = []
    for leg in legs:
        setting = overrides.get(leg.index, LegOverride())
        leg_targets = targets
        if setting.station_carbs_g is not None:
            leg_targets = replace(
                targets, station_carbs_g=setting.station_carbs_g
            )
        fuel = solve_leg(
            leg, products, leg_targets,
            second_half=leg.start_seconds >= race_seconds / 2.0,
            caffeine=bounds.get(leg.index, (0.0, 0.0)),
            drink_mix=setting.drink_mix,
        )
        solved.append(_nudged(replace(fuel, override=setting), setting.nudges))

    return FuelPlan(
        legs=tuple(solved),
        products=tuple(products),
        targets=targets,
        carry=_carry_loads(solved, products, carry_legs or []),
        spikes=_realise_spikes(solved, spikes),
    )


def _check_overrides(
    overrides: dict[int, LegOverride],
    legs: list[Leg],
    products: list[Product],
) -> None:
    """Refuse a setting that would otherwise change nothing, or the wrong thing.

    Each of these is a mistake that solves quietly: a leg that does not exist
    is ignored, a drink-mix count on a shelf with no drink mix is an empty
    pack, and a drink-mix nudge is a second control for a number the leg's
    count already sets -- and sets better, because the count rebalances.
    """
    known = sorted(leg.index for leg in legs)
    has_mix = any(p.is_drink_mix for p in products)
    for index, setting in overrides.items():
        if index not in known:
            raise ValueError(
                "override for leg {}, which does not exist; legs are {}".format(
                    index, ", ".join(str(k) for k in known)))
        if setting.nudges and len(setting.nudges) != len(products):
            raise ValueError(
                "leg {}: {} nudges for a shelf of {} products".format(
                    index, len(setting.nudges), len(products)))
        for product, delta in zip(products, setting.nudges):
            if product.is_drink_mix and delta:
                raise ValueError(
                    "leg {}: {} is drink mix and is not nudged; set the leg's "
                    "count with drink_mix instead".format(index, product.name))
        if setting.drink_mix is not None:
            if setting.drink_mix < 0:
                raise ValueError("leg {}: drink_mix {} is negative".format(
                    index, setting.drink_mix))
            if setting.drink_mix and not has_mix:
                raise ValueError(
                    "leg {}: drink_mix {} but the shelf carries no drink "
                    "mix".format(index, setting.drink_mix))


def _nudged(fuel: LegFuel, nudges: tuple[int, ...]) -> LegFuel:
    """Apply the runner's deltas to a solved leg, clamped at zero.

    Clamping is not an error: a later dial move can shrink the solved base
    under a stored delta, and that is a consequence, not a mistake. What is
    recorded is the delta that actually landed, so the words never claim an
    edit bigger than the one made.
    """
    if not any(nudges):
        return fuel
    counts = tuple(max(0, n + d) for n, d in zip(fuel.counts, nudges))
    applied = tuple(c - n for c, n in zip(counts, fuel.counts))
    return replace(fuel, counts=counts, nudges=applied)


def _carry_loads(
    solved: list[LegFuel], products: list[Product], carry_legs: list[Leg]
) -> tuple[CarryLoad, ...]:
    """Sum each fuelling leg's allocation into the drop bag that supplies it.

    A fuelling leg belongs to the carry leg it starts in, so every unit is
    counted once and the pack lists add up to the race total.
    """
    loads = []
    for carry in carry_legs:
        counts = [0] * len(products)
        covers = []
        for fuel in solved:
            if carry.start_i <= fuel.leg.start_i < carry.end_i:
                covers.append(fuel.leg.index)
                counts = [a + b for a, b in zip(counts, fuel.counts)]
        loads.append(
            CarryLoad(
                leg=carry,
                products=tuple(products),
                counts=tuple(counts),
                covers=tuple(covers),
            )
        )
    return tuple(loads)
