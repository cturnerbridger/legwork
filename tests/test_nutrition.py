"""Tests for the product table and the leg fuel solver.

Almost nothing here is a measurement. The targets are chosen, the palatability
rules are heuristics, and the weight penalty is a tunable constant. What these
tests defend is that the solver does what it says with the numbers it is given:
exact on the grid, inside every cap, additive across legs, and unchanged by the
order of the CSV.
"""
from __future__ import annotations

from dataclasses import replace
import datetime as dt
import inspect
import itertools
import math
import textwrap

import pytest

from legwork_ultra import nutrition
from legwork_ultra.aidstations import FOOD, Leg, Station
from legwork_ultra.nutrition import (
    CATEGORIES,
    CLIMB_TERRAIN,
    DEFAULT_MIX_ML,
    DESCENT_TERRAIN,
    DISSOLVED_CATEGORIES,
    SALT_TO_SODIUM_MG,
    FuelPlan,
    FuelTargets,
    LegFuel,
    LegOverride,
    Product,
    Spike,
    _band_cost,
    _handling_cost,
    _unit_bounds,
    build_fuel_plan,
    caffeine_bounds,
    load_products,
    solve_leg,
    spike_swallows,
    spike_targets,
)
from legwork_ultra.pacing import terrain_label

TAILWIND = Product("Tailwind", 54, 200, 51, 630, 0, "drink_mix",
                   DEFAULT_MIX_ML)
BAR = Product("Bar", 68, 256, 38, 172, 0, "bar")
GEL = Product("Gel", 40, 90, 23, 16, 0, "gel")
CAFF_GEL = Product("Gel, caffeine", 40, 90, 23, 16, 30, "gel")
CRISPS = Product("Crisps", 24, 120, 16, 136, 0, "savoury")
TABLET = Product("Pro Plus", 1.6, 0, 0, 0, 50, "tablet")
ELECTROLYTE = Product("Electrolyte sachet", 6.62, 4, 1, 330, 0,
                      "electrolyte", 500.0)
SHELF = [TAILWIND, BAR, GEL, CRISPS, TABLET]

START = dt.datetime(2026, 9, 25, 8, 0)


def fake_leg(hours, ascent=100.0, descent=100.0, dark=0.0, index=1,
             start_h=0.0, start_station=None):
    """A leg with only the fields the fuel solver reads."""
    return Leg(index=index, start_station=start_station, end_station=None,
               start_i=0, end_i=100, start_km=0.0, end_km=hours * 5.0,
               ascent=ascent, descent=descent,
               start_seconds=start_h * 3600.0,
               end_seconds=(start_h + hours) * 3600.0,
               start_clock=START + dt.timedelta(hours=start_h),
               end_clock=START + dt.timedelta(hours=start_h + hours),
               dark_fraction=dark)


def write_csv(tmp_path, text):
    path = tmp_path / "nutrition.csv"
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


GOOD_CSV = """\
    name,unit_g,kcal,carbs_g,sodium_mg,caffeine_mg,category
    Tailwind,54,200,51,630,0,drink_mix
    Bar,68,256,38,172,0,bar
"""


class TestProduct:
    def test_carb_density_is_carbohydrate_per_gram_carried(self):
        """The number that decides what goes in the pack."""
        assert TAILWIND.carb_density == pytest.approx(51 / 54)
        assert BAR.carb_density == pytest.approx(38 / 68)
        assert TAILWIND.carb_density > BAR.carb_density

    def test_salt_converts_from_sodium_at_four_hundred(self):
        """Source figures arrived in both units: UK packets label salt in grams,
        US products label sodium in milligrams. Sodium is canonical and salt is
        derived, so the report can print the number on the packet.
        """
        assert SALT_TO_SODIUM_MG == 400.0
        assert BAR.salt_g == pytest.approx(172 / 400)
        assert Product("x", 10, 0, 0, 400, 0, "gel").salt_g == 1.0

    def test_caffeine_is_a_property_of_a_row_not_a_product_type(self):
        """The caffeine gel is an ordinary row distinguished only by a non-zero
        caffeine figure. The prototype treated caffeine as a modifier on gels
        and put 120 mg in a single leg."""
        assert CAFF_GEL.has_caffeine
        assert not GEL.has_caffeine
        assert CAFF_GEL.category == GEL.category

    def test_solids_are_bars_and_savouries(self):
        assert BAR.is_solid and CRISPS.is_solid
        assert not GEL.is_solid and not TAILWIND.is_solid


class TestLoadProducts:
    def test_the_sample_table_loads(self, products_csv_path):
        products = load_products(products_csv_path)
        assert len(products) == 6
        assert sum(1 for p in products if p.is_drink_mix) == 1
        assert sum(1 for p in products if p.has_caffeine) == 1

    def test_a_name_with_a_comma_in_it_survives_the_csv(self, products_csv_path):
        names = [p.name for p in load_products(products_csv_path)]
        assert "Savoury Bites, mini pack" in names

    def test_products_load_with_their_numbers(self, tmp_path):
        products = load_products(write_csv(tmp_path, GOOD_CSV))
        assert products[0] == TAILWIND
        assert products[1] == BAR

    def test_a_missing_column_says_which_one(self, tmp_path):
        """Not a KeyError from somewhere inside a parser."""
        path = write_csv(tmp_path, """\
            name,unit_g,kcal,carbs_g,category
            Bar,68,256,38,bar
        """)
        with pytest.raises(ValueError, match="sodium_mg, caffeine_mg"):
            load_products(path)

    def test_an_empty_table_is_an_error(self, tmp_path):
        path = write_csv(
            tmp_path,
            "name,unit_g,kcal,carbs_g,sodium_mg,caffeine_mg,category\n",
        )
        with pytest.raises(ValueError, match="no products"):
            load_products(path)

    def test_a_number_that_is_not_a_number_names_the_line(self, tmp_path):
        path = write_csv(tmp_path, """\
            name,unit_g,kcal,carbs_g,sodium_mg,caffeine_mg,category
            Bar,68,256,lots,172,0,bar
        """)
        with pytest.raises(ValueError, match="line 2: carbs_g is not a number"):
            load_products(path)

    def test_a_weightless_unit_is_an_error(self, tmp_path):
        """carb_density divides by unit weight."""
        path = write_csv(tmp_path, """\
            name,unit_g,kcal,carbs_g,sodium_mg,caffeine_mg,category
            Ghost,0,256,38,172,0,bar
        """)
        with pytest.raises(ValueError, match="unit_g must be positive"):
            load_products(path)

    def test_an_unknown_category_is_rejected(self, tmp_path):
        """A typo here would silently disable the drink-mix cap, which is the
        binding constraint of the whole plan -- the solver would then fill the
        pack with the densest product and there would be no water to drink it
        with. Loudly wrong beats quietly wrong.
        """
        path = write_csv(tmp_path, """\
            name,unit_g,kcal,carbs_g,sodium_mg,caffeine_mg,category
            Tailwind,54,200,51,630,0,drinkmix
        """)
        with pytest.raises(ValueError, match="not one of"):
            load_products(path)

    def test_a_nameless_product_is_rejected(self, tmp_path):
        path = write_csv(tmp_path, """\
            name,unit_g,kcal,carbs_g,sodium_mg,caffeine_mg,category
            ,54,200,51,630,0,drink_mix
        """)
        with pytest.raises(ValueError, match="no name"):
            load_products(path)

    def test_a_negative_figure_is_rejected(self, tmp_path):
        path = write_csv(tmp_path, """\
            name,unit_g,kcal,carbs_g,sodium_mg,caffeine_mg,category
            Bar,68,256,-38,172,0,bar
        """)
        with pytest.raises(ValueError, match="carbs_g is negative"):
            load_products(path)


class TestTheCostFunctionHasNoBonuses:
    def test_every_penalty_is_non_negative(self):
        """The load-bearing property of the whole cost function.

        A negative per-unit term would pay the solver to carry more of
        something, without limit, and would also break the pruning bound -- the
        search only works because no deeper node can lower the cost. Preferences
        are therefore penalties on the disfavoured option, never credits for the
        favoured one.
        """
        t = FuelTargets()
        for penalty in (
            t.weight_penalty, t.gel_excess_penalty,
            t.same_product_excess_penalty, t.gel_on_climb_penalty,
            t.solid_on_descent_penalty, t.savoury_early_penalty,
        ):
            assert penalty >= 0

    def test_the_terrain_sets_name_labels_terrain_label_can_return(self):
        """Guards against a rename in pacing.py silently switching off the
        terrain rules, which would fail no other test."""
        producible = {
            terrain_label(a, d)
            for a in range(0, 1200, 50) for d in range(0, 1200, 50)
        }
        assert CLIMB_TERRAIN <= producible
        assert DESCENT_TERRAIN <= producible
        assert not CLIMB_TERRAIN & DESCENT_TERRAIN


class TestSolveLeg:
    def test_the_allocation_lands_on_the_target(self):
        leg = fake_leg(2.0)
        fuel = solve_leg(leg, SHELF, FuelTargets())
        assert fuel.target_carbs == pytest.approx(150.0)
        assert abs(fuel.miss) <= 16  # one unit of the smallest product

    def test_a_leg_with_no_time_in_it_gets_nothing(self):
        """derive_legs drops zero-length legs, but a plan-less leg has no hours
        and must not become a division by zero here."""
        fuel = solve_leg(fake_leg(0.0), SHELF, FuelTargets())
        assert fuel.units == 0
        assert fuel.carbs_per_hour == 0.0
        assert fuel.sodium_mg_per_hour == 0.0
        assert fuel.sodium_flag((300.0, 800.0)) == ""

    def test_the_drink_mix_cap_holds_even_when_it_ruins_the_fit(self):
        """The cap is water, not supply: a sachet needs about 500 ml and the
        vest holds a litre. Tailwind is the densest thing on the shelf by a wide
        margin, so without this the solver would carry nothing else and there
        would be nothing to mix it with.
        """
        leg = fake_leg(6.0)  # 450 g target, nine sachets' worth
        fuel = solve_leg(leg, [TAILWIND], FuelTargets(drink_mix_per_leg=2))
        assert fuel.counts == (2,)
        assert fuel.miss < -300  # badly short, and correctly so

    def test_raising_the_cap_raises_the_count(self):
        leg = fake_leg(6.0)
        relaxed = solve_leg(leg, [TAILWIND], FuelTargets(drink_mix_per_leg=9))
        assert relaxed.counts == (9,)

    def test_the_plan_does_not_depend_on_the_order_of_the_table(self):
        """Reordering the shopping list must not change what you carry. This is
        the claim the strict pruning bound exists for: cutting at `>=` would
        discard branches holding allocations that merely tie, and the answer
        would fall to CSV row order."""
        leg = fake_leg(3.0, dark=1.0)
        forward = solve_leg(leg, SHELF, FuelTargets())
        backward = solve_leg(leg, list(reversed(SHELF)), FuelTargets())
        assert forward.carbs == backward.carbs
        assert forward.weight_g == backward.weight_g
        assert (sorted(p.name for p, n in forward.items for _ in range(n))
                == sorted(p.name for p, n in backward.items
                          for _ in range(n)))

    def test_no_one_product_dominates_a_long_leg(self):
        """The design specified a gel cap only. On this shelf that left the
        worst monotony unpriced: leg 1 of the real course came back as eight
        Clif Bars, which fits the target 0.6 g better than a mixed allocation
        and is not a plan anyone would follow.
        """
        fuel = solve_leg(fake_leg(4.73, ascent=1200, descent=300), SHELF,
                         FuelTargets())
        assert max(fuel.counts) <= FuelTargets().max_same_product_per_leg
        assert len(fuel.items) >= 3

    def test_solids_are_chosen_uphill_and_avoided_downhill(self):
        """You can chew while hiking; you cannot while running downhill.

        Posed against two products identical in every respect but category, so
        nothing except the terrain rule can decide it. On the real shelf the rule
        rarely gets a say: it is a tie-break, and an exact carbohydrate fit
        usually settles the question first.
        """
        chew = Product("Chew", 40, 90, 23, 16, 0, "bar")
        soft = Product("Soft", 40, 90, 23, 16, 0, "gel")
        shelf = [chew, soft]

        down = solve_leg(fake_leg(1.0, ascent=50, descent=900), shelf,
                         FuelTargets())
        up = solve_leg(fake_leg(1.0, ascent=900, descent=50), shelf,
                       FuelTargets())
        assert down.counts[shelf.index(chew)] == 0
        assert up.counts[shelf.index(soft)] == 0
        assert down.carbs == up.carbs

    def test_a_shelf_of_one_product_still_produces_a_plan(self):
        fuel = solve_leg(fake_leg(1.0), [BAR], FuelTargets())
        assert fuel.counts == (2,)  # 76 g against a 75 g target


class TestUnitBounds:
    """What the search is allowed to consider, and why each number is safe.

    A cap is an exclusion, not a price: anything above it is unreachable, not
    expensive. So every cap here has to be an upper bound on the count in some
    optimal allocation, and the tests say which argument makes it one.
    """

    def test_a_carbohydrate_product_is_bounded_by_the_target(self):
        """Past the target by more than one unit, dropping one strictly
        improves the fit, so no optimum lives up there."""
        bounds = _unit_bounds([GEL], FuelTargets(), 100.0, 0.0, 0.0)
        assert bounds == [math.ceil(100.0 / 23) + 1]

    def test_a_product_that_serves_no_demand_is_bounded_at_zero(self):
        """The tablet's old bound, now falling out of the general rule rather
        than a zero-carbohydrate special case."""
        assert _unit_bounds([TABLET], FuelTargets(), 100.0, 0.0, 0.0) == [0]

    def test_a_sodium_product_is_bounded_by_the_top_of_the_band(self):
        """Same argument as carbohydrate, one-sided: past the ceiling another
        sachet only adds band distance, weight and handling."""
        bounds = _unit_bounds([ELECTROLYTE], FuelTargets(), 100.0, 3784.0, 0.0)
        assert bounds == [math.ceil(3784.0 / 330) + 1]

    def test_a_carbohydrate_product_is_never_bounded_by_its_sodium(self):
        """The tempting mistake. Tailwind carries 630 mg a sachet, so a sodium
        cap would bite well below the carbohydrate one -- and a leg is allowed
        to want the next sachet for its grams and pay the band penalty
        willingly. A cap would forbid what the objective was prepared to buy.
        """
        low = _unit_bounds([TAILWIND], replace(FuelTargets(),
                                               drink_mix_per_leg=99),
                           300.0, 630.0, 0.0)
        assert low == [math.ceil(300.0 / 51) + 1]

    def test_the_drink_mix_cap_still_applies_on_top(self):
        """That one is a constraint of the model -- how much water you can
        carry -- rather than a search bound."""
        targets = replace(FuelTargets(), drink_mix_per_leg=2)
        assert _unit_bounds([TAILWIND], targets, 300.0, 0.0, 0.0) == [2]

    def test_a_zero_sodium_ceiling_bounds_a_sodium_product_at_zero(self):
        """A leg with no hours has no rate to be outside a band, so there is
        nothing for a sachet to fix."""
        assert _unit_bounds([ELECTROLYTE], FuelTargets(), 100.0, 0.0, 0.0) == [0]


class TestTheBoundIsFoundNotAsserted:
    def test_an_empty_leg_costs_what_the_search_says_it_costs(self):
        """best_cost used to be seeded with `target`, which was the all-zero
        allocation's cost only for as long as the objective was carbohydrate
        alone. Seeding a bound the objective has outgrown makes every
        allocation fail the leaf test and hands back all zeros with a
        fabricated cost, so the seed is now infinity and the first leaf -- the
        all-zero one, because every product's loop starts at zero -- discovers
        it.
        """
        fuel = solve_leg(fake_leg(3.0), [GEL], FuelTargets())
        assert fuel.counts[0] > 0


class TestFuelPlan:
    @pytest.fixture
    def plan(self):
        legs = [
            fake_leg(3.0, ascent=800, descent=100, index=1, start_h=0.0),
            fake_leg(2.0, ascent=100, descent=800, index=2, start_h=3.0,
                     dark=1.0),
            fake_leg(1.0, ascent=200, descent=200, index=3, start_h=5.0,
                     dark=1.0),
        ]
        return build_fuel_plan(legs, SHELF, FuelTargets())

    def test_the_race_total_is_the_sum_of_the_legs(self, plan):
        """The same no-double-counting property the pacing partition has."""
        assert plan.total_carbs == pytest.approx(
            sum(leg.carbs for leg in plan.legs)
        )
        assert plan.total_weight_g == pytest.approx(
            sum(leg.weight_g for leg in plan.legs)
        )
        assert plan.total_target_carbs == pytest.approx(75.0 * 6.0)

    def test_every_leg_is_fuelled(self, plan):
        assert len(plan.legs) == 3
        assert all(leg.units > 0 for leg in plan.legs)

    def test_the_solver_places_no_caffeine_of_its_own(self, plan):
        """`plan` is built with no `dark`, so there are no spikes and the only
        caffeine that could appear is caffeine the carbohydrate solver chose --
        which it no longer can."""
        assert plan.spikes == ()
        assert plan.total_caffeine_mg == 0

    def test_counts_for_a_product_lines_up_with_the_legs(self, plan):
        counts = plan.counts_for(BAR)
        assert len(counts) == len(plan.legs)
        i = plan.products.index(BAR)
        assert counts == [leg.counts[i] for leg in plan.legs]

    def test_a_different_shopping_list_gives_a_different_plan(self):
        """The race-agnosticism guard: products are data, and the engine must
        not know what a Hula Hoop is."""
        legs = [fake_leg(3.0, index=1)]
        five = build_fuel_plan(legs, SHELF, FuelTargets())
        one = build_fuel_plan(legs, [GEL], FuelTargets())
        assert one.legs[0].counts != five.legs[0].counts
        assert one.total_weight_g != five.total_weight_g
        assert one.legs[0].items[0][0] is GEL

    def test_a_race_with_no_legs_does_not_explode(self):
        empty = build_fuel_plan([], SHELF, FuelTargets())
        assert empty.total_carbs == 0
        assert empty.mean_sodium_mg_per_hour == 0.0
        assert empty.flagged_legs == []


class TestSodiumIsAnObjective:
    """Distance outside the band, priced.

    The band is one-sided at each end and flat in the middle, which is the
    point: inside it there is nothing to buy, so the term is silent on any leg
    that is already fine and cannot trade carbohydrate accuracy for a sodium
    number that was never a problem.
    """

    def test_a_leg_inside_the_band_pays_nothing(self):
        """Two Tailwind over two hours is 630 mg/h, comfortably inside, so the
        allocation is the one carbohydrate alone would have chosen."""
        leg = fake_leg(2.0)
        targets = replace(FuelTargets(), carbs_per_hour=51.0)
        with_term = solve_leg(leg, [TAILWIND, GEL], targets)
        without = solve_leg(leg, [TAILWIND, GEL],
                            replace(targets, sodium_penalty=0.0))
        assert with_term.counts == without.counts

    def test_a_low_leg_buys_a_sachet_it_would_not_have_bought(self):
        leg = fake_leg(3.0)
        targets = replace(FuelTargets(), carbs_per_hour=20.0)
        shelf = [GEL, ELECTROLYTE]
        assert solve_leg(leg, shelf,
                         replace(targets, sodium_penalty=0.0)).counts[1] == 0
        assert solve_leg(leg, shelf, targets).counts[1] > 0

    def test_it_will_not_buy_past_the_top_of_the_band(self):
        """Every sachet after the ceiling adds distance rather than closing
        it, so the term turns around."""
        leg = fake_leg(1.0)
        fuel = solve_leg(leg, [GEL, ELECTROLYTE],
                         replace(FuelTargets(), carbs_per_hour=20.0))
        assert fuel.sodium_mg / leg.hours <= FuelTargets().sodium_band[1]

    def test_the_term_is_a_penalty_and_never_a_bonus(self):
        """The house rule. A leg that lands inside the band is not made
        cheaper for it -- it simply stops paying."""
        targets = FuelTargets()
        inside = _band_cost(600.0 * 2.0, 2.0, targets)
        assert inside == 0.0
        assert _band_cost(100.0 * 2.0, 2.0, targets) > 0.0
        assert _band_cost(2000.0 * 2.0, 2.0, targets) > 0.0

    def test_a_leg_with_no_hours_has_no_rate_to_price(self):
        assert _band_cost(500.0, 0.0, FuelTargets()) == 0.0

    def test_at_zero_weight_the_answer_is_the_old_one(
        self, alpine_fuel, alpine_legs, alpine_carry_legs, alpine_products, alpine_dark
    ):
        """The measurement that licenses the whole change: with the term
        switched off the extended solver reproduces today's plan leg for leg,
        so anything that moves later moved because sodium was priced and not
        because the search changed.

        Every argument `alpine_fuel` gets, this gets -- carry legs and darkness
        included. A comparison that quietly dropped the clock would be against
        a plan no run produces.
        """
        baseline = [
            (2, 2, 1, 1, 0, 0),
            (0, 3, 2, 0, 0, 0),
            (1, 4, 3, 3, 0, 0),
            (0, 3, 2, 2, 2, 0),
            (2, 1, 1, 1, 0, 0),
            (2, 0, 2, 2, 0, 0),
            (1, 4, 0, 0, 2, 0),
            (1, 1, 4, 1, 0, 0),
        ]
        off = build_fuel_plan(
            alpine_legs, list(alpine_products),
            replace(FuelTargets(), sodium_penalty=0.0, handling_penalty=0.0),
            carry_legs=alpine_carry_legs, dark=alpine_dark,
        )
        assert [lf.counts for lf in off.legs] == baseline

    def test_the_pruned_search_still_finds_the_best_allocation(self):
        """The exactness test, re-made now that a term has joined the
        objective. Brute-force every allocation inside the bounds and compare
        costs, not counts: ties are real -- two products of equal carbohydrate
        and equal weight cost exactly the same -- so the honest claim is that
        the search finds *a* cheapest allocation, not a particular one.

        The lesson it guards: the second cut compares a node's carbohydrate
        overshoot against the best *total* found so far, not against the node's
        own cost. Sodium is non-negative like every other term, so no leaf is
        ever cheaper than an overshoot its ancestor already carried -- which is
        why the cut survived the change untouched and why this passes.
        """
        leg = fake_leg(2.5)
        # Palatability and excess penalties off, so the objective here is
        # exactly the three terms this brute force computes. Anything left on
        # would make the comparison a test of the test.
        targets = replace(
            FuelTargets(), carbs_per_hour=40.0,
            gel_on_climb_penalty=0.0, solid_on_descent_penalty=0.0,
            savoury_early_penalty=0.0, gel_excess_penalty=0.0,
            same_product_excess_penalty=0.0,
        )
        shelf = [TAILWIND, GEL, CRISPS, ELECTROLYTE]
        fuel = solve_leg(leg, shelf, targets)

        def cost_of(counts):
            carbs = sum(p.objective_carbs_g * n
                        for p, n in zip(shelf, counts))
            weight = sum(targets.weight_penalty * p.unit_g * n
                         for p, n in zip(shelf, counts))
            sodium = sum(p.sodium_mg * n for p, n in zip(shelf, counts))
            return (abs(carbs - fuel.target_carbs) + weight
                    + _band_cost(sodium, leg.hours, targets))

        bounds = _unit_bounds(shelf, targets, fuel.target_carbs,
                              targets.sodium_band[1] * leg.hours, 0.0)
        brute = min(
            itertools.product(*(range(b + 1) for b in bounds)), key=cost_of
        )
        assert cost_of(fuel.counts) == pytest.approx(cost_of(brute))


class TestTheRealCourse:
    def test_every_leg_lands_within_one_unit_of_its_target(self, alpine_fuel):
        """The tolerance is the smallest product on the shelf, because that is
        the resolution the integer grid actually has."""
        smallest = min(p.carbs_g for p in alpine_fuel.carb_products)
        for leg in alpine_fuel.legs:
            assert abs(leg.miss) <= smallest

    def test_the_race_hits_its_carbohydrate_target(self, alpine_fuel):
        assert alpine_fuel.total_target_carbs == pytest.approx(75.0 * 22.0, abs=1)
        assert alpine_fuel.total_carbs == pytest.approx(
            alpine_fuel.total_target_carbs, abs=20
        )

    def test_the_pack_is_a_weight_a_person_would_carry(self, alpine_fuel):
        """2.6 kg of food, and with no drop bags all of it starts on your back.
        Heavy but carryable, which is what makes the no-handover default an
        honest plan rather than a wish."""
        assert 2.0 < alpine_fuel.total_weight_g / 1000 < 3.5

    def test_the_drink_mix_cap_holds_on_every_leg(self, alpine_fuel):
        i = [p.is_drink_mix for p in alpine_fuel.products].index(True)
        cap = alpine_fuel.targets.drink_mix_per_leg
        assert all(leg.counts[i] <= cap for leg in alpine_fuel.legs)

    def test_no_leg_falls_outside_the_guidance_band(self, alpine_fuel):
        """Four legs used to. With this shelf sodium was very nearly a
        function of drink-mix count and the drink mix is capped by water, so
        every low leg had zero sachets and the high one was at the cap -- there
        was no move available, which is what made reporting it the honest
        answer at the time. A sodium source that is not also a carbohydrate
        source is the move.
        """
        flags = {
            leg.leg.index: leg.sodium_flag(alpine_fuel.targets.sodium_band)
            for leg in alpine_fuel.legs
            if leg.sodium_flag(alpine_fuel.targets.sodium_band)
        }
        assert flags == {}

    def test_the_swing_across_the_race_stays_bounded(self, alpine_fuel):
        """With the electrolyte capsule available, the swing stays near 2x."""
        rates = [leg.sodium_mg / leg.leg.hours for leg in alpine_fuel.legs]
        assert max(rates) / min(rates) < 2.2

    def test_the_electrolyte_goes_where_the_drink_mix_could_not(self, alpine_fuel):
        """Only legs whose sodium rate was short get a capsule."""
        i = [p.is_electrolyte for p in alpine_fuel.products].index(True)
        placed = {leg.leg.index for leg in alpine_fuel.legs if leg.counts[i]}
        assert placed == {2}

    def test_the_carbohydrate_fit_pays_for_it_and_the_price_is_small(
        self, alpine_fuel
    ):
        """The sachet cost 2.2 g across a 1,650 g race: 0.1 g an hour, the
        trade its gram of sugar and its weight bought, and worth stating as a
        number rather than asserting that nothing was given up. The capsule
        that replaced it carries no carbohydrate and measured 0.8 g *better*
        than no electrolyte at all: without one, sodium has to be bought with
        carbohydrate the leg did not want. The bound is the claim either way."""
        assert sum(abs(leg.miss) for leg in alpine_fuel.legs) < 12.0

    def test_a_swallowed_electrolyte_asks_the_leg_for_no_water(self, alpine_fuel):
        """A swallowed capsule has zero ml_per_unit, so placing it on leg 2
        adds no water demand."""
        i = [p.is_electrolyte for p in alpine_fuel.products].index(True)
        assert alpine_fuel.products[i].ml_per_unit == 0
        assert alpine_fuel.legs[1].counts[i] == 1
        assert alpine_fuel.legs[1].mix_units == 0
        assert alpine_fuel.concentrated_legs == []

    def test_the_drop_bags_hold_the_whole_race_and_no_more(self,
                                                           alpine_crew_fuel):
        """Every unit is packed exactly once: five bags, nine legs, one total.
        Only reachable behind --drop-bags now, and still worth guarding -- it is
        the claim that makes a lost bag cost exactly the legs listed."""
        assert len(alpine_crew_fuel.carry) == 5
        assert sum(c.weight_g for c in alpine_crew_fuel.carry) == pytest.approx(
            alpine_crew_fuel.total_weight_g
        )
        assert (sum(c.units for c in alpine_crew_fuel.carry)
                == alpine_crew_fuel.total_units)
        packed = sorted(i for c in alpine_crew_fuel.carry for i in c.covers)
        assert packed == [leg.leg.index for leg in alpine_crew_fuel.legs]

    def test_by_default_there_is_one_load_covering_every_leg(self, alpine_fuel):
        """The default is no handover anywhere, so the whole race is one bag:
        the same arithmetic with the partition collapsed to a single cell."""
        assert len(alpine_fuel.carry) == 1
        load = alpine_fuel.carry[0]
        assert load.covers == tuple(lf.leg.index for lf in alpine_fuel.legs)
        assert load.weight_g == pytest.approx(alpine_fuel.total_weight_g)

    def test_the_categories_the_table_uses_are_the_ones_the_rules_know(
        self, alpine_fuel
    ):
        assert {p.category for p in alpine_fuel.products} <= set(CATEGORIES)

    def test_solving_the_whole_race_is_fast_enough_to_be_in_the_report(
        self, alpine_route, alpine_legs, products_csv_path
    ):
        """It is an exact search over an integer grid, not a heuristic."""
        import time

        from legwork_ultra.nutrition import load_products

        products = load_products(products_csv_path)
        t0 = time.perf_counter()
        build_fuel_plan(alpine_legs, products, FuelTargets())
        assert time.perf_counter() - t0 < 2.0


class TestMixVolume:
    def test_a_drink_mix_gets_the_default_volume_when_the_column_is_absent(
        self, tmp_path
    ):
        """Every file written before this column existed must load unchanged."""
        products = load_products(write_csv(tmp_path, GOOD_CSV))
        assert products[0].ml_per_unit == DEFAULT_MIX_ML
        assert products[1].ml_per_unit == 0.0

    def test_the_column_overrides_the_default_one_row_at_a_time(self, tmp_path):
        products = load_products(write_csv(tmp_path, """\
            name,unit_g,kcal,carbs_g,sodium_mg,caffeine_mg,category,ml_per_unit
            Tailwind,54,200,51,630,0,drink_mix,750
            Bar,68,256,38,172,0,bar,
        """))
        assert products[0].ml_per_unit == 750.0
        assert products[1].ml_per_unit == 0.0

    def test_a_non_numeric_volume_names_the_file_and_the_line(self, tmp_path):
        with pytest.raises(ValueError, match="line 2: ml_per_unit"):
            load_products(write_csv(tmp_path, """\
                name,unit_g,kcal,carbs_g,sodium_mg,caffeine_mg,category,ml_per_unit
                Tailwind,54,200,51,630,0,drink_mix,a litre
            """))

    def test_a_negative_volume_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="ml_per_unit is negative"):
            load_products(write_csv(tmp_path, """\
                name,unit_g,kcal,carbs_g,sodium_mg,caffeine_mg,category,ml_per_unit
                Tailwind,54,200,51,630,0,drink_mix,-500
            """))

    def test_the_real_shelf_states_a_volume_for_every_powder(
        self, alpine_products
    ):
        """The question the column answers is what has to be dissolved, not
        what the row is called. Two categories can arrive as powder and on
        this shelf only the drink mix does: the electrolyte is a capsule you
        swallow, and its row says 0 rather than inherit the 500 ml a blank
        would give it."""
        volumes = sorted((p.category, p.ml_per_unit) for p in alpine_products
                         if p.category in DISSOLVED_CATEGORIES)
        assert volumes == [("drink_mix", 500.0), ("electrolyte", 0.0)]
        assert all(p.ml_per_unit == 0.0 for p in alpine_products
                   if p.category not in DISSOLVED_CATEGORIES)


def fake_station(name="Mid Station"):
    """A station with the only property the credit reads: existing."""
    return Station(name=name, lat=46.1, lon=10.5, kind="Aid station",
                   capabilities=frozenset({FOOD}), comment="", index=0,
                   km=10.0, ele=1800.0, snap_error_m=0.0)


class TestStationCredit:
    def test_a_leg_that_starts_at_a_station_is_credited(self):
        leg = fake_leg(2.0, start_station=fake_station())
        plain = solve_leg(leg, [GEL], FuelTargets())
        credited = solve_leg(leg, [GEL], FuelTargets(station_carbs_g=50.0))
        assert plain.target_carbs == pytest.approx(150.0)
        assert credited.target_carbs == pytest.approx(100.0)
        assert credited.station_credit_g == pytest.approx(50.0)

    def test_the_opening_leg_is_not_credited(self):
        """There is nothing to eat on the start line, so leg 1 pays in full."""
        leg = fake_leg(2.0)
        assert leg.start_station is None
        credited = solve_leg(leg, [GEL], FuelTargets(station_carbs_g=50.0))
        assert credited.target_carbs == pytest.approx(150.0)
        assert credited.station_credit_g == 0.0

    def test_the_credit_never_drives_the_target_below_zero(self):
        leg = fake_leg(0.5, start_station=fake_station())
        credited = solve_leg(leg, [GEL], FuelTargets(station_carbs_g=500.0))
        assert credited.target_carbs == 0.0
        assert credited.station_credit_g == pytest.approx(37.5)
        assert credited.units == 0

    def test_the_default_credit_of_zero_changes_nothing(self, alpine_legs,
                                                        alpine_products):
        """The regression guard: the dial at rest is today's plan."""
        plain = build_fuel_plan(alpine_legs, alpine_products)
        dialled = build_fuel_plan(alpine_legs, alpine_products,
                                  FuelTargets(station_carbs_g=0.0))
        assert [lf.counts for lf in dialled.legs] == \
            [lf.counts for lf in plain.legs]

    def test_seven_food_stations_credit_seven_of_the_eight_legs(
        self, alpine_legs, alpine_products
    ):
        fuel = build_fuel_plan(alpine_legs, alpine_products,
                               FuelTargets(station_carbs_g=60.0))
        credited = [lf.leg.index for lf in fuel.legs if lf.station_credit_g]
        assert credited == [2, 3, 4, 5, 6, 7, 8]


class TestFluid:
    def test_the_fluid_rate_changes_no_allocation(self, alpine_legs,
                                                  alpine_products):
        """It is reporting, which is why it is not a grid dial."""
        a = build_fuel_plan(alpine_legs, alpine_products,
                            FuelTargets(fluid_ml_per_hour=300.0))
        b = build_fuel_plan(alpine_legs, alpine_products,
                            FuelTargets(fluid_ml_per_hour=900.0))
        assert [lf.counts for lf in a.legs] == [lf.counts for lf in b.legs]

    def test_the_implied_volume_is_the_rate_times_the_hours(self):
        lf = LegFuel(leg=fake_leg(2.0), products=(GEL,), counts=(1,),
                     target_carbs=150.0, fluid_ml_per_hour=600.0)
        assert lf.fluid_ml == pytest.approx(1200.0)

    def test_a_leg_whose_sachets_ask_for_more_than_it_drinks_is_strong(self):
        lf = LegFuel(leg=fake_leg(1.5), products=(TAILWIND, GEL),
                     counts=(2, 0), target_carbs=112.5,
                     fluid_ml_per_hour=500.0)
        assert lf.mix_units == 2
        assert lf.mix_ml == pytest.approx(1000.0)
        assert lf.fluid_ml == pytest.approx(750.0)
        assert lf.ml_per_mix_unit == pytest.approx(375.0)
        assert lf.concentration_flag == "strong"

    def test_a_dilute_leg_is_not_flagged(self):
        """Only the strong direction is flagged.

        Dilute is not a problem: you drink plain water alongside. On the real
        course at 500 ml/h four of the nine legs come out dilute, so flagging
        that direction too would fire on most of the race and mean nothing.
        """
        lf = LegFuel(leg=fake_leg(5.0), products=(TAILWIND, GEL),
                     counts=(2, 0), target_carbs=375.0,
                     fluid_ml_per_hour=500.0)
        assert lf.ml_per_mix_unit == pytest.approx(1250.0)
        assert lf.concentration_flag == ""

    def test_a_leg_with_no_sachet_has_no_concentration_at_all(self):
        lf = LegFuel(leg=fake_leg(1.0), products=(TAILWIND, GEL),
                     counts=(0, 3), target_carbs=75.0,
                     fluid_ml_per_hour=500.0)
        assert lf.mix_units == 0
        assert lf.ml_per_mix_unit is None
        assert lf.concentration_flag == ""

    def test_the_rate_is_flagged_against_the_guidance_band(self, alpine_legs,
                                                           alpine_products):
        """The dial range is wider than the band so a flag is reachable."""
        low = build_fuel_plan(alpine_legs, alpine_products,
                             FuelTargets(fluid_ml_per_hour=300.0))
        mid = build_fuel_plan(alpine_legs, alpine_products,
                             FuelTargets(fluid_ml_per_hour=500.0))
        high = build_fuel_plan(alpine_legs, alpine_products,
                              FuelTargets(fluid_ml_per_hour=900.0))
        assert (low.fluid_flag(), mid.fluid_flag(), high.fluid_flag()) == \
            ("low", "", "high")

    def test_a_flat_sachet_cap_implies_a_two_fold_spread_in_rate(
        self, alpine_fuel
    ):
        """A flat sachet cap per leg produces wildly varying hourly fluid rates."""
        cap = alpine_fuel.targets.drink_mix_per_leg
        rates = [cap * DEFAULT_MIX_ML / lf.leg.hours for lf in alpine_fuel.legs]
        assert min(rates) == pytest.approx(234.4, abs=1.0)
        assert max(rates) == pytest.approx(468.8, abs=1.0)
        assert max(rates) / min(rates) == pytest.approx(2.00, abs=0.02)




class TestTheTabletIsAnOrdinaryRow:
    def test_tablet_is_a_category_the_loader_accepts(self, tmp_path):
        """Nothing about it is special-cased. It is a row like any other and
        every consequence falls out of the zero in the carbs column."""
        assert "tablet" in CATEGORIES
        products = load_products(write_csv(tmp_path, """\
            name,unit_g,kcal,carbs_g,sodium_mg,caffeine_mg,category
            Pro Plus,1.6,0,0,0,50,tablet
        """))
        assert products[0] == TABLET

    def test_it_carries_caffeine_and_no_carbohydrate(self):
        assert TABLET.has_caffeine
        assert TABLET.carbs_g == 0
        assert not TABLET.is_solid
        assert not TABLET.is_drink_mix

    def test_the_solver_never_places_it(self):
        """A zero-carbohydrate unit can only add cost to a carbohydrate
        objective, so its bound is zero. This is what takes caffeine out of the
        solver without a rule saying so."""
        fuel = solve_leg(fake_leg(3.0), [GEL, TABLET], FuelTargets())
        assert fuel.counts[1] == 0

    def test_the_sample_shelf_has_the_tablet_and_not_the_caffeine_gel(
        self, alpine_products
    ):
        names = [p.name for p in alpine_products]
        assert "Caffeine Tablet" in names
        assert not any("caffeine" in n.casefold() and p.category == "gel" for n, p in zip(names, alpine_products))

    def test_dropping_the_caffeine_gel_cannot_change_the_carbohydrate_plan(
        self, alpine_legs, alpine_products
    ):
        """The gel shared unit_g and carbs_g with the plain one and only ever
        displaced it, so the two shelves solve identically. That equality is
        what makes the caffeine deletions in the next tasks free."""
        with_gel = list(alpine_products) + [
            Product("High5 Energy Gel, caffeine", 40, 90, 23, 16, 30, "gel")
        ]
        a = build_fuel_plan(alpine_legs, list(alpine_products))
        b = build_fuel_plan(alpine_legs, with_gel)
        assert a.total_weight_g == pytest.approx(b.total_weight_g)
        assert a.total_carbs == pytest.approx(b.total_carbs)
        assert a.total_units == b.total_units


class TestTheElectrolyteCategory:
    """A row whose carbohydrate is incidental.

    The lesson this encodes cost a measurement: with the sachet priced as an
    ordinary 1 g carbohydrate product and no sodium term at all, the solver
    took two to four of them on six of nine legs purely as a granularity shim,
    and leg 7 reached 1,639 mg/h of sodium as a side effect. The category is
    what stops a gram from being worth buying.
    """

    def test_it_is_a_category_the_loader_accepts(self, tmp_path):
        assert "electrolyte" in CATEGORIES
        products = load_products(write_csv(tmp_path, """\
            name,unit_g,kcal,carbs_g,sodium_mg,caffeine_mg,category
            Electrolyte sachet,6.62,4,1,330,0,electrolyte
        """))
        assert products[0] == ELECTROLYTE

    def test_an_unknown_category_is_still_an_error(self, tmp_path):
        with pytest.raises(ValueError):
            load_products(write_csv(tmp_path, """\
                name,unit_g,kcal,carbs_g,sodium_mg,caffeine_mg,category
                Mystery,10,0,0,0,0,electrolytes
            """))

    def test_it_gets_the_default_volume_like_any_other_powder(self, tmp_path):
        """It is a powder that goes in a bottle, so it asks for water whether
        or not it brings carbohydrate with it."""
        products = load_products(write_csv(tmp_path, """\
            name,unit_g,kcal,carbs_g,sodium_mg,caffeine_mg,category
            Electrolyte sachet,6.62,4,1,330,0,electrolyte
        """))
        assert products[0].ml_per_unit == DEFAULT_MIX_ML

    def test_the_objective_cannot_see_its_carbohydrate(self):
        assert ELECTROLYTE.carbs_g == 1
        assert ELECTROLYTE.objective_carbs_g == 0.0
        assert GEL.objective_carbs_g == GEL.carbs_g

    def test_its_gram_still_counts_in_every_total(self):
        """Ignored by the objective, never by the arithmetic. What you eat is
        what you eat."""
        leg = LegFuel(leg=fake_leg(2.0), products=(GEL, ELECTROLYTE),
                      counts=(1, 3), target_carbs=23.0)
        assert leg.carbs == pytest.approx(26.0)
        assert leg.sodium_mg == pytest.approx(16 + 3 * 330)

    def test_it_is_not_drawn_as_a_carbohydrate_series(self):
        """theme.categorical raises on a sixth slot, and a bar of one gram is
        not information anyway."""
        plan = FuelPlan(
            legs=(LegFuel(leg=fake_leg(2.0), products=(GEL, ELECTROLYTE),
                          counts=(1, 1), target_carbs=23.0),),
            products=(GEL, ELECTROLYTE), targets=FuelTargets(),
        )
        assert plan.carb_products == (GEL,)

    def test_it_counts_towards_the_concentration_guard(self):
        """mix_units asks which units need water, not which are called drink
        mix. Defining it by category would make the flag vanish the moment a
        powder arrived under a different name."""
        leg = LegFuel(leg=fake_leg(1.0), products=(GEL, ELECTROLYTE),
                      counts=(1, 2), target_carbs=23.0,
                      fluid_ml_per_hour=500.0)
        assert leg.mix_units == 2
        assert leg.concentration_flag == "strong"


class TestCarbProducts:
    def test_only_the_carbohydrate_bearing_products_are_charted(
        self, alpine_fuel
    ):
        """theme.categorical raises on a sixth series. A zero-carb row has no
        bar to draw, so the five-slot rule is kept by construction rather than
        by an exception in the chart."""
        assert len(alpine_fuel.products) == 6
        assert len(alpine_fuel.carb_products) == 4
        assert all(p.objective_carbs_g > 0 for p in alpine_fuel.carb_products)

    def test_they_keep_the_shelf_order(self, alpine_fuel):
        order = [alpine_fuel.products.index(p) for p in alpine_fuel.carb_products]
        assert order == sorted(order)


class TestSpikeTargets:
    """Dusk and the circadian trough, as clock times.

    The whole point of anchoring to the clock: every other ETA in this report is
    stop-free, so anything placed by position inherits that error. A spike does
    not.
    """

    @staticmethod
    def legs_and_dark(start, hours, dusk_h=None, dawn_h=None):
        legs = [fake_leg(hours / 2.0, index=1, start_h=0.0),
                fake_leg(hours / 2.0, index=2, start_h=hours / 2.0)]
        for leg in legs:
            object.__setattr__(leg, "start_clock",
                               start + dt.timedelta(
                                   seconds=leg.start_seconds))
            object.__setattr__(leg, "end_clock",
                               start + dt.timedelta(seconds=leg.end_seconds))
        dark = []
        if dusk_h is not None:
            dark = [(start + dt.timedelta(hours=dusk_h),
                     start + dt.timedelta(hours=dawn_h))]
        return legs, dark

    def test_darkness_onset_is_the_first_target(self):
        legs, dark = self.legs_and_dark(START, 22.0, dusk_h=11.7, dawn_h=22.0)
        names = [n for n, _t in spike_targets(legs, dark)]
        assert names[0] == "dusk"
        assert spike_targets(legs, dark)[0][1] == START + dt.timedelta(
            hours=11.7)

    def test_the_circadian_midpoint_is_the_second(self):
        legs, dark = self.legs_and_dark(START, 22.0, dusk_h=11.7, dawn_h=22.0)
        targets = dict(spike_targets(legs, dark))
        assert targets["the circadian low"] == dt.datetime(2026, 9, 26, 4, 0)

    def test_a_race_finishing_before_dusk_gets_no_spikes(self):
        legs, dark = self.legs_and_dark(START, 6.0)
        assert spike_targets(legs, dark) == []

    def test_a_race_that_never_reaches_three_in_the_morning_gets_one(self):
        legs, dark = self.legs_and_dark(START, 14.0, dusk_h=11.7, dawn_h=14.0)
        names = [n for n, _t in spike_targets(legs, dark)]
        assert names == ["dusk"]

    def test_a_race_starting_in_the_dark_has_no_dusk_transition(self):
        """Darkness the race begins in is not an onset: there is no moment when
        the light goes, so there is nothing to time a spike to."""
        start = dt.datetime(2026, 9, 25, 2, 0)
        legs, dark = self.legs_and_dark(start, 6.0, dusk_h=0.0, dawn_h=2.7)
        names = [n for n, _t in spike_targets(legs, dark)]
        assert "dusk" not in names

    def test_no_legs_means_no_spikes(self):
        assert spike_targets([], []) == []


class TestSpikeSwallows:
    def test_the_lag_moves_the_swallow_back(self):
        legs, dark = TestSpikeTargets.legs_and_dark(
            START, 22.0, dusk_h=11.7, dawn_h=22.0)
        spikes = spike_swallows(legs, dark, onset_min=45.0)
        dusk = next(s for s in spikes if s.name == "dusk")
        assert dusk.swallow == dusk.target - dt.timedelta(minutes=45)

    def test_zero_lag_swallows_on_the_target(self):
        legs, dark = TestSpikeTargets.legs_and_dark(
            START, 22.0, dusk_h=11.7, dawn_h=22.0)
        spikes = spike_swallows(legs, dark, onset_min=0.0)
        assert all(s.swallow == s.target for s in spikes)

    def test_two_targets_in_one_leg_merge_rather_than_double_dose(self):
        legs, dark = TestSpikeTargets.legs_and_dark(
            START, 22.0, dusk_h=19.0, dawn_h=22.0)
        spikes = spike_swallows(legs, dark, onset_min=45.0)
        assert len(spikes) == 1
        assert "and" in spikes[0].name

    def test_the_leg_index_is_the_leg_the_swallow_lands_in(self):
        legs, dark = TestSpikeTargets.legs_and_dark(
            START, 22.0, dusk_h=11.7, dawn_h=22.0)
        for spike in spike_swallows(legs, dark):
            leg = legs[spike.leg_index - 1]
            assert leg.start_clock <= spike.swallow < leg.end_clock

    def test_the_synthetic_course_puts_them_at_1906_and_0315(
        self, alpine_legs, alpine_dark
    ):
        """Onset lag moves the second spike from leg 8 back into leg 7."""
        spikes = spike_swallows(alpine_legs, alpine_dark, onset_min=45.0)
        assert [s.swallow.strftime("%a %H:%M") for s in spikes] == [
            "Fri 19:06", "Sat 03:15"
        ]
        assert [s.leg_index for s in spikes] == [4, 7]

    def test_without_the_lag_the_second_spike_lands_in_a_later_leg(
        self, alpine_legs, alpine_dark
    ):
        """The measurement that justifies modelling onset at all."""
        lagged = spike_swallows(alpine_legs, alpine_dark, onset_min=45.0)
        raw = spike_swallows(alpine_legs, alpine_dark, onset_min=0.0)
        assert raw[1].leg_index == 8
        assert lagged[1].leg_index == 7


class TestCaffeineByBounds:
    """The clock names the leg; the solver names the units.

    A floor and a ceiling in milligrams, which is the unit that lets a 50 mg
    tablet and two 30 mg gels be compared at all. The old design capped
    caffeine *units* per leg, which could not tell those apart, and then
    dropped tablets onto a finished allocation -- correct only because the
    tablet carries no carbohydrate, and silently wrong on any shelf where the
    caffeine came in a gel.
    """

    def test_a_leg_with_no_spike_gets_no_caffeine(self):
        assert caffeine_bounds([TABLET], (), FuelTargets()) == {}

    def test_a_spike_leg_gets_a_floor_and_a_narrow_ceiling(self):
        spike = Spike(name="dusk", target=START, swallow=START, leg_index=5)
        bounds = caffeine_bounds([TABLET], (spike,), FuelTargets())
        assert bounds == {5: (100.0, 149.0)}

    def test_the_ceiling_is_one_milligram_under_a_spare_dose(self):
        """That width is the whole trick. Wide enough to reach the floor with
        whatever the shelf offers -- one 50 mg tablet, two 30 mg gels --
        narrow enough that it can never buy a dose nobody asked for."""
        spike = Spike(name="dusk", target=START, swallow=START, leg_index=1)
        bounds = caffeine_bounds([CAFF_GEL], (spike,), FuelTargets())
        assert bounds == {1: (100.0, 129.0)}

    def test_a_shelf_with_no_caffeine_has_no_bounds(self):
        """Spikes are still found and still reported; they just come back with
        nothing placed against them, which is the honest answer for a shelf
        that cannot deliver one."""
        spike = Spike(name="dusk", target=START, swallow=START, leg_index=2)
        assert caffeine_bounds([GEL, TAILWIND], (spike,), FuelTargets()) == {}

    def test_the_race_cap_binds_from_the_last_spike_backwards(self):
        """Where the cap binds, the milligrams that survive are the ones
        nearest the circadian low. The old reverse solve got that ordering as
        a side effect; here it is the statement of an assumption."""
        a = Spike(name="dusk", target=START, swallow=START, leg_index=1)
        b = Spike(name="low", target=START, swallow=START, leg_index=6)
        targets = replace(FuelTargets(), caffeine_cap_mg=150.0)
        bounds = caffeine_bounds([TABLET], (a, b), targets)
        assert bounds[6][0] == 100.0
        assert bounds[1][0] == 50.0

    def test_the_solver_reaches_the_floor_from_a_gel_when_that_is_the_shelf(
        self,
    ):
        """The case the old design could not express. A caffeinated gel is a
        carbohydrate product, so dropping it on a finished allocation would
        disturb the balance the solver just struck -- but as a bound it is
        solved *with* the carbohydrate, and the leg comes out fed and dosed.
        """
        leg = fake_leg(3.0)
        fuel = solve_leg(leg, [GEL, CAFF_GEL],
                         replace(FuelTargets(), carbs_per_hour=30.0),
                         caffeine=(100.0, 129.0))
        assert 100.0 <= fuel.caffeine_mg <= 129.0
        assert abs(fuel.miss) < 23.0

    def test_a_ceiling_is_a_ceiling(self):
        leg = fake_leg(3.0)
        fuel = solve_leg(leg, [GEL, TABLET], FuelTargets(),
                         caffeine=(100.0, 149.0))
        assert fuel.caffeine_mg <= 149.0

    def test_the_default_is_no_caffeine_at_all(self):
        """An absent leg reads as (0, 0), which is what the design asks for
        everywhere except the two anchors."""
        fuel = solve_leg(fake_leg(3.0), [GEL, TABLET], FuelTargets())
        assert fuel.caffeine_mg == 0.0

    def test_the_solver_takes_bounds_and_not_an_allowance(self):
        """An earlier design deleted a per-leg caffeine *allowance* in units,
        and this is not that coming back. Units cannot compare a 50 mg tablet
        with a 30 mg gel; milligrams can, and a floor is a demand where an
        allowance was only ever a permission.
        """
        names = set(inspect.signature(solve_leg).parameters)
        assert names == {"leg", "products", "targets", "second_half",
                         "caffeine", "drink_mix"}

    def test_nothing_mutates_a_solved_leg_any_more(self):
        assert not hasattr(nutrition, "place_spikes")
        assert not hasattr(nutrition, "caffeine_tablet")

    def test_the_plan_no_longer_reports_caffeine_it_did_not_place(self):
        """off_spike_caffeine_mg existed to confess that a caffeinated
        carbohydrate product would get scattered by the carbohydrate solver.
        With caffeine bounded per leg there is no scattering left to
        confess."""
        assert not hasattr(FuelPlan, "off_spike_caffeine_mg")
        assert not hasattr(FuelPlan, "off_spike_legs")

    def test_the_real_plan_does_not_move_on_this_shelf(self, alpine_fuel):
        """Pro Plus carries no carbohydrate, so bounding it reaches the same
        two legs the mutation used to reach. The rewrite is a change of
        mechanism, not of answer -- which is the only way to tell it is
        correct."""
        assert len(alpine_fuel.spikes) == 2
        assert sum(s.mg for s in alpine_fuel.spikes) == pytest.approx(200.0)
        assert alpine_fuel.total_caffeine_mg == pytest.approx(200.0)
        assert all(s.units > 0 for s in alpine_fuel.spikes)

    def test_no_leg_outside_a_spike_carries_caffeine(self, alpine_fuel):
        """Structural now rather than incidental. It used to be true because
        only a zero-carbohydrate tablet was ever placed, and a caffeinated gel
        would have quietly broken it; it is true now because every other leg is
        bounded at zero."""
        spiked = {s.leg_index for s in alpine_fuel.spikes}
        for leg in alpine_fuel.legs:
            if leg.leg.index not in spiked:
                assert leg.caffeine_mg == 0.0

    def test_the_race_total_never_exceeds_the_cap(self, alpine_fuel):
        """Also structural: the cap is spent across the floors before the
        solver sees any of them, so there is no allocation that can overrun
        it."""
        assert alpine_fuel.total_caffeine_mg <= (
            alpine_fuel.targets.caffeine_cap_mg
        )


class TestTheHandlingCost:
    """A price on the number of things you open, not on what they contain.

    This is what "prefer one package over two" became. There is no term that
    rewards a combined product: a bonus would let the solver buy a worse
    carbohydrate fit with a virtue, and the house rule forbids it. Charging for
    units gets the same answer from the other side -- a product that does two
    jobs wins by needing fewer wrappers, not by being admired.
    """

    def test_it_prefers_the_product_that_does_two_jobs(self):
        """One 51 g sachet against three 16 g packets for the same
        carbohydrate. Identical on grams-eaten; three things to open rather
        than one."""
        leg = fake_leg(1.0)
        targets = replace(FuelTargets(), carbs_per_hour=49.0,
                          weight_penalty=0.0)
        fuel = solve_leg(leg, [TAILWIND, CRISPS], targets)
        assert fuel.units < solve_leg(
            leg, [TAILWIND, CRISPS], replace(targets, handling_penalty=0.0)
        ).units

    def test_it_loses_every_argument_with_the_band(self, alpine_fuel):
        """Subordination is the whole calibration. At 0.5 a leg falls back
        out of the band to save four wrappers, which is the trade nobody
        wanted; 0.25 buys the unit reduction and keeps every leg inside.
        """
        flags = [leg.sodium_flag(alpine_fuel.targets.sodium_band)
                 for leg in alpine_fuel.legs]
        assert not any(flags)
        assert alpine_fuel.targets.handling_penalty == 0.25

    def test_it_is_a_penalty_and_never_a_bonus(self):
        """More units is more cost, monotonically. There is no count that is
        rewarded."""
        targets = replace(FuelTargets(), weight_penalty=0.0)
        costs = [
            _handling_cost(n, targets) for n in range(6)
        ]
        assert costs == sorted(costs)
        assert costs[0] == 0.0

    def test_it_buys_fewer_things_across_the_whole_race(
        self, alpine_fuel, alpine_legs, alpine_carry_legs, alpine_products, alpine_dark
    ):
        """60 units down to 56. Four fewer wrappers for 1.6 g of carbohydrate
        fit, which is the trade the number was chosen for.

        `carry_legs` and `dark` are passed because `alpine_fuel` has them, and
        without the clock there are no caffeine spikes and so no tablets --
        which would remove units from the comparison rather than from the
        plan, and could invert this assertion while nothing was wrong.
        """
        loose = build_fuel_plan(
            alpine_legs, list(alpine_products),
            replace(FuelTargets(), handling_penalty=0.0),
            carry_legs=alpine_carry_legs, dark=alpine_dark,
        )
        assert alpine_fuel.total_units < loose.total_units


def _solve_real(leg, legs, products, targets, dark, **kw):
    """One real leg, solved the way `build_fuel_plan` solves it."""
    race = legs[-1].end_seconds
    spikes = spike_swallows(legs, dark, targets.caffeine_onset_min)
    bounds = caffeine_bounds(products, spikes, targets)
    return solve_leg(leg, products, targets,
                     second_half=leg.start_seconds >= race / 2.0,
                     caffeine=bounds.get(leg.index, (0.0, 0.0)), **kw)


def _mix(fuel):
    return sum(n for p, n in zip(fuel.products, fuel.counts) if p.is_drink_mix)


class TestAnExactDrinkMixCount:
    """The per-leg sachet dial is a count, not a cap.

    Under the sodium objective a cap is dead travel on most legs: leg 2 carries
    one sachet at every cap from one to six, because a second takes it above
    the band. A cap only takes sachets away, and the runner asked to put them
    in. So a leg that is set carries exactly what it was set to.
    """

    def test_an_exact_count_replaces_the_cap_in_the_bounds(self):
        """Raised past the cap and lowered below the demand: the count is the
        bound, in both directions, because a floor under a smaller cap would
        make the leg infeasible."""
        capped = replace(FuelTargets(), drink_mix_per_leg=2)
        assert _unit_bounds([TAILWIND], capped, 300.0, 0.0, 0.0,
                            drink_mix=4) == [4]
        assert _unit_bounds([TAILWIND], capped, 300.0, 0.0, 0.0,
                            drink_mix=0) == [0]
        assert _unit_bounds([TAILWIND], capped, 300.0, 0.0, 0.0) == [2]

    def test_a_product_that_is_not_drink_mix_ignores_the_count(self):
        assert _unit_bounds([GEL], FuelTargets(), 100.0, 0.0, 0.0,
                            drink_mix=4) == [math.ceil(100.0 / 23) + 1]

    def test_a_count_is_carried_exactly_on_every_real_leg(
        self, alpine_legs, alpine_products, alpine_dark
    ):
        """Every leg, every count on the dial: the leg carries that many,
        including where the solver would never choose it."""
        for leg in alpine_legs:
            for n in range(5):
                fuel = _solve_real(leg, alpine_legs, alpine_products,
                                   FuelTargets(), alpine_dark, drink_mix=n)
                assert _mix(fuel) == n, (leg.index, n, fuel.counts)

    def test_leg_two_at_four_carries_four(
        self, alpine_legs, alpine_products, alpine_dark
    ):
        """Four sachets on leg 2 forces all four into the pack."""
        fuel = _solve_real(alpine_legs[1], alpine_legs, alpine_products,
                           FuelTargets(), alpine_dark, drink_mix=4)
        assert _mix(fuel) == 4
        assert fuel.counts[0] == 4

    def test_leg_two_at_two_carries_the_second_sachet_no_cap_could(
        self, alpine_legs, alpine_products, alpine_dark
    ):
        """At any cap >= 1, leg 2 chooses 0 sachets; pinned to 2, it carries 2."""
        for cap in range(1, 7):
            at = replace(FuelTargets(), drink_mix_per_leg=cap)
            assert _mix(_solve_real(alpine_legs[1], alpine_legs, alpine_products,
                                    at, alpine_dark)) == 0
        fuel = _solve_real(alpine_legs[1], alpine_legs, alpine_products,
                           FuelTargets(), alpine_dark, drink_mix=2)
        assert _mix(fuel) == 2

    def test_the_count_the_cap_chose_reproduces_the_capped_answer(
        self, alpine_legs, alpine_products, alpine_dark
    ):
        """The capped optimum is feasible under the pin and wins its ties in
        the same search order, so an exact solve at the capped count must
        return it. Tested on every leg, credit and cap, not trusted."""
        checked = 0
        for leg in alpine_legs:
            credits = (range(0, 101, 10) if leg.start_station is not None
                       else (0,))
            for credit in credits:
                for cap in range(5):
                    at = replace(FuelTargets(), station_carbs_g=float(credit),
                                 drink_mix_per_leg=cap)
                    capped = _solve_real(leg, alpine_legs, alpine_products, at,
                                         alpine_dark)
                    exact = _solve_real(leg, alpine_legs, alpine_products, at,
                                         alpine_dark, drink_mix=_mix(capped))
                    assert exact.counts == capped.counts, (
                        leg.index, credit, cap)
                    checked += 1
        assert checked == 5 + 7 * 11 * 5

    def test_no_count_is_the_solver_it_always_was(
        self, alpine_legs, alpine_products, alpine_dark, alpine_fuel
    ):
        """`None` is the master cap, so the default path is untouched."""
        for leg, lf in zip(alpine_legs, alpine_fuel.legs):
            fuel = _solve_real(leg, alpine_legs, alpine_products, FuelTargets(),
                               alpine_dark, drink_mix=None)
            assert fuel.counts == lf.counts


def _nudge(products, name, d):
    """A nudge vector for the real shelf: `d` of one product, by name."""
    return tuple(d if p.name == name else 0 for p in products)


@pytest.fixture(scope="module")
def plan_with(alpine_legs, alpine_carry_legs, alpine_products, alpine_dark):
    """The real plan under a map of per-leg settings."""
    def build(overrides):
        return build_fuel_plan(alpine_legs, alpine_products,
                               carry_legs=alpine_carry_legs, dark=alpine_dark,
                               overrides=overrides)
    return build


class TestLegOverrides:
    """The runner's per-leg settings, over the race-wide masters.

    The masters are `FuelTargets` and keep their meaning; a `LegOverride`
    says where one leg departs from them. The regression guard for every
    reader who changes nothing is that no override is today's plan.
    """

    def test_none_means_use_the_master(self):
        assert not LegOverride().pinned
        assert LegOverride(station_carbs_g=0.0).pinned
        assert LegOverride(drink_mix=0).pinned
        assert not LegOverride(nudges=(0, -1)).pinned

    def test_no_overrides_is_todays_plan_exactly(
        self, plan_with, alpine_fuel, alpine_legs
    ):
        """An empty map, and a map of all-None settings, are both the plan
        with no map -- counts, spikes and all."""
        for overrides in ({}, {leg.index: LegOverride() for leg in alpine_legs}):
            plan = plan_with(overrides)
            assert [lf.counts for lf in plan.legs] == [
                lf.counts for lf in alpine_fuel.legs]
            assert plan.spikes == alpine_fuel.spikes

    def test_a_credit_moves_only_its_own_leg(self, plan_with, alpine_fuel):
        """80 g of food at the station leg 3 starts from."""
        plan = plan_with({3: LegOverride(station_carbs_g=80.0)})
        leg3 = plan.legs[2]
        assert leg3.station_credit_g == 80.0
        assert leg3.target_carbs == pytest.approx(
            alpine_fuel.legs[2].target_carbs - 80.0)
        assert leg3.carbs == pytest.approx(leg3.target_carbs, abs=16.0)
        assert leg3.counts != alpine_fuel.legs[2].counts
        for a, b in zip(plan.legs, alpine_fuel.legs):
            if a.leg.index != 3:
                assert a.counts == b.counts

    def test_pinning_drink_mix_overrides_the_cap_per_leg(self, plan_with):
        """Four sachets on leg 1, two on leg 2, one on leg 3."""
        plan = plan_with({1: LegOverride(drink_mix=4),
                          2: LegOverride(drink_mix=2),
                          3: LegOverride(drink_mix=1)})
        one, two, three = plan.legs[:3]
        assert one.counts[0] == 4
        assert two.counts[0] == 2
        assert three.counts[0] == 1
        assert three.override.pinned

    def test_four_sachets_on_a_short_leg_are_flagged_not_refused(
        self, plan_with
    ):
        """Four sachets on a ~2h leg is flagged strong and high sodium."""
        plan = plan_with({2: LegOverride(drink_mix=4)})
        leg2 = plan.legs[1]
        assert leg2.concentration_flag == "strong"
        assert leg2.sodium_flag(plan.targets.sodium_band) == "high"

    def test_a_nudge_edits_the_allocation_and_not_the_target(
        self, plan_with, alpine_fuel, alpine_products
    ):
        """Nine gels out of a leg that has three: clamped at zero, the
        applied delta is what landed, and the miss says what it cost."""
        plan = plan_with({3: LegOverride(
            nudges=_nudge(alpine_products, "Energy Gel", -9))})
        leg3 = plan.legs[2]
        assert alpine_fuel.legs[2].counts == (1, 4, 3, 3, 0, 0)
        assert leg3.counts == (1, 4, 0, 3, 0, 0)
        assert leg3.nudges == (0, 0, -3, 0, 0, 0)
        assert leg3.target_carbs == alpine_fuel.legs[2].target_carbs
        assert leg3.miss == pytest.approx(-69.0, abs=0.5)
        assert leg3.nudge_words == "3 fewer Energy Gel"
        assert not leg3.override.pinned

    def test_a_nudge_survives_a_move_of_its_legs_dials(
        self, plan_with, alpine_fuel, alpine_products
    ):
        """Stored as a delta, so it lands on whatever the dials now choose."""
        plan = plan_with({8: LegOverride(
            drink_mix=2, nudges=_nudge(alpine_products, "Energy Gel", -1))})
        base_gels = alpine_fuel.legs[7].counts[2]
        assert base_gels >= 1
        assert plan.legs[7].counts[0] == 2
        assert plan.legs[7].nudges == (0, 0, -1, 0, 0, 0)

    def test_a_nudge_is_reported_by_the_flags_it_moves(
        self, plan_with, alpine_fuel, alpine_products
    ):
        """Leg 2 without its capsule: sodium falls out of the band to low."""
        band = alpine_fuel.targets.sodium_band
        assert alpine_fuel.legs[1].sodium_flag(band) == ""
        plan = plan_with({2: LegOverride(
            nudges=_nudge(alpine_products, "Salt Capsule", -1))})
        leg2 = plan.legs[1]
        assert leg2.counts[5] == 0
        assert leg2.sodium_mg_per_hour < band[0]
        assert leg2.sodium_flag(band) == "low"

    def test_the_spikes_are_read_back_after_the_nudges(
        self, plan_with, alpine_products
    ):
        """The swallow card reads the nudged legs, so it never promises a
        tablet the runner took out."""
        plan = plan_with({4: LegOverride(
            nudges=_nudge(alpine_products, "Caffeine Tablet", -1))})
        assert plan.legs[3].counts[4] == 1
        assert [(s.leg_index, s.units, s.mg) for s in plan.spikes] == [
            (4, 1, 50.0), (7, 2, 100.0)]
        assert plan.legs[3].nudge_words == "1 fewer Caffeine Tablet"


class TestOverridesThatCannotBeMet:
    """Each of these would otherwise solve to something without a word."""

    def test_a_leg_that_does_not_exist(self, plan_with):
        with pytest.raises(ValueError, match="leg 10, which does not exist"):
            plan_with({10: LegOverride()})

    def test_a_nudge_the_wrong_length_for_the_shelf(self, plan_with):
        with pytest.raises(ValueError, match="1 nudges for a shelf of 6"):
            plan_with({4: LegOverride(nudges=(1,))})

    def test_a_drink_mix_nudge_names_the_setting_that_does_the_job(
        self, plan_with, alpine_products
    ):
        """Two controls for one count in one row, and the worse of the two
        would win whenever the runner reached for it first."""
        with pytest.raises(ValueError, match="set the leg's count with "
                                             "drink_mix instead"):
            plan_with({4: LegOverride(nudges=_nudge(
                alpine_products, "Isotonic Drink Mix", 1))})

    def test_a_negative_count(self, plan_with):
        with pytest.raises(ValueError, match="drink_mix -1 is negative"):
            plan_with({4: LegOverride(drink_mix=-1)})

    def test_a_count_on_a_shelf_with_no_drink_mix(
        self, alpine_legs, alpine_products, alpine_dark
    ):
        """Would otherwise solve to an empty pack: no leaf can make the
        count, so the search ends where it started."""
        shelf = [p for p in alpine_products if not p.is_drink_mix]
        with pytest.raises(ValueError, match="shelf carries no drink mix"):
            build_fuel_plan(alpine_legs, shelf, dark=alpine_dark,
                            overrides={2: LegOverride(drink_mix=1)})

    def test_a_count_of_zero_on_that_shelf_is_simply_true(
        self, alpine_legs, alpine_products, alpine_dark
    ):
        shelf = [p for p in alpine_products if not p.is_drink_mix]
        plan = build_fuel_plan(alpine_legs, shelf, dark=alpine_dark,
                               overrides={2: LegOverride(drink_mix=0)})
        assert plan.legs[1].carbs == pytest.approx(plan.legs[1].target_carbs, abs=16.0)


class TestCaffeineANudgeMoved:
    """The solver always lands inside a leg's caffeine bounds; a nudge
    answers to neither. So the flags exist for the edit, and they read the
    same two numbers the solver was held to."""

    def test_each_leg_keeps_the_bounds_it_was_solved_against(self, alpine_fuel):
        bounds = {lf.leg.index: lf.caffeine for lf in alpine_fuel.legs
                  if lf.caffeine != (0.0, 0.0)}
        assert bounds == {4: (100.0, 149.0), 7: (100.0, 149.0)}

    def test_an_unnudged_plan_raises_no_caffeine_flag(self, alpine_fuel):
        assert [lf.caffeine_flag for lf in alpine_fuel.legs] == [""] * 8
        assert alpine_fuel.caffeine_cap_flag() == ""

    def test_a_tablet_out_is_short_of_the_spike(
        self, plan_with, alpine_products
    ):
        plan = plan_with({4: LegOverride(
            nudges=_nudge(alpine_products, "Caffeine Tablet", -1))})
        assert plan.legs[3].caffeine_mg == 50.0
        assert plan.legs[3].caffeine_flag == "50 mg short of the spike"

    def test_a_tablet_in_is_over_the_spike_measured_from_the_floor(
        self, plan_with, alpine_products
    ):
        """150 mg is past the 149 mg ceiling, and the flag says 50 over
        rather than 1: the floor is the dose the clock asked for, and the
        ceiling is only the solver's slack."""
        plan = plan_with({4: LegOverride(
            nudges=_nudge(alpine_products, "Caffeine Tablet", 1))})
        assert plan.legs[3].caffeine_flag == "50 mg over the spike"

    def test_caffeine_on_a_leg_the_clock_did_not_name(
        self, plan_with, alpine_products
    ):
        plan = plan_with({2: LegOverride(
            nudges=_nudge(alpine_products, "Caffeine Tablet", 1))})
        assert plan.legs[1].caffeine_flag == "50 mg off the clock"

    def test_the_race_total_is_flagged_against_the_cap(
        self, plan_with, alpine_products
    ):
        """Two tablets more on each spike leg is 400 mg, which is the cap
        and not above it. A third anywhere else is."""
        more = _nudge(alpine_products, "Caffeine Tablet", 2)
        at_cap = plan_with({4: LegOverride(nudges=more),
                            7: LegOverride(nudges=more)})
        assert at_cap.total_caffeine_mg == 400.0
        assert at_cap.legs[3].caffeine_flag == "100 mg over the spike"
        assert at_cap.legs[6].caffeine_flag == "100 mg over the spike"
        assert at_cap.caffeine_cap_flag() == ""
        over = plan_with({4: LegOverride(nudges=more),
                          7: LegOverride(nudges=more),
                          2: LegOverride(nudges=_nudge(
                              alpine_products, "Caffeine Tablet", 1))})
        assert over.caffeine_cap_flag() == "450 mg, above the 400 mg cap"
