"""The precomputed solution grid, one leg at a time.

The grid has no expectations of its own. Every point is asserted equal to a
fresh `solve_leg` at the same position, given that leg's caffeine bounds, which
is the only claim worth making: the page is allowed to sum counts precisely
because Python produced them. A test that hardcoded an allocation would be
testing the solver twice and the grid not at all.
"""
from __future__ import annotations

from dataclasses import replace
import json

import pytest

from legwork_ultra.grid import (
    DRINK_MIX_CHOICES,
    FLUID_CHOICES,
    STATION_CARBS_CHOICES,
    choices,
    key,
    payload,
    solve_grid,
)
from legwork_ultra.nutrition import (
    FuelTargets,
    LegOverride,
    Product,
    build_fuel_plan,
    caffeine_bounds,
    solve_leg,
    spike_swallows,
)

#: The electrolyte the runner carried before the capsule: a gram of
#: carbohydrate that the objective does not count.
SACHET = Product("Electrolyte sachet", 6.62, 4, 1, 330, 0, "electrolyte", 500.0)


@pytest.fixture(scope="module")
def sachet_fuel(alpine_legs, alpine_products, alpine_dark):
    """The real plan on a shelf carrying the sachet in place of the capsule."""
    shelf = [SACHET if p.is_electrolyte else p for p in alpine_products]
    return build_fuel_plan(alpine_legs, shelf, dark=alpine_dark)


class TestTheDialChoices:
    def test_the_station_credit_is_eleven_ten_gram_steps(self):
        assert STATION_CARBS_CHOICES == tuple(float(g) for g in range(0, 101, 10))

    def test_the_drink_mix_dial_is_zero_to_four(self):
        assert DRINK_MIX_CHOICES == (0, 1, 2, 3, 4)

    def test_the_fluid_dial_is_thirteen_fifty_millilitre_steps(self):
        assert FLUID_CHOICES == tuple(float(ml) for ml in range(300, 901, 50))

    def test_the_plans_own_position_is_always_a_choice(self):
        """A slider that cannot return to where the report opened is a broken
        control. An off-grid `--station-carbs 65` adds a tick rather than being
        rounded away behind the runner's back."""
        assert choices(STATION_CARBS_CHOICES, 65.0)[6:8] == (60.0, 65.0)

    def test_an_on_grid_position_adds_nothing(self):
        assert choices(STATION_CARBS_CHOICES, 60.0) == STATION_CARBS_CHOICES

    def test_an_unset_leg_adds_nothing_either(self):
        """A leg's own setting is passed whether or not the runner made one,
        and `None` is not a tick."""
        assert choices(DRINK_MIX_CHOICES, 2, None) == DRINK_MIX_CHOICES


class TestTheKey:
    def test_a_cap_and_a_count_are_different_keys(self):
        """They are different answers: at a cap of two leg 2 carries one
        sachet, and at exactly two it carries two."""
        assert key(40.0, 2) == "40x2"
        assert key(40.0, 2, exact=True) == "40=2"


class TestEveryPointIsARealSolve:
    def test_one_grid_per_leg(self, alpine_grid, alpine_legs):
        assert [g.leg_index for g in alpine_grid] == [
            leg.index for leg in alpine_legs]

    def test_there_are_seven_hundred_and_eighty_positions(self, alpine_grid):
        """Eleven credits by five caps and five counts on every leg that
        starts at a station, and one credit on the leg that does not: 780
        solves across the eight food legs."""
        assert [len(g.counts) for g in alpine_grid] == [10] + [110] * 7
        assert sum(len(g.counts) for g in alpine_grid) == 780

    def test_the_first_leg_has_no_credit_to_set(self, alpine_grid, alpine_legs):
        """It starts on a start line, where there is nothing to eat."""
        assert alpine_legs[0].start_station is None
        assert alpine_grid[0].station_carbs == (0.0,)

    def test_every_point_equals_a_fresh_solve(self, alpine_grid, alpine_legs,
                                              alpine_products, alpine_dark):
        """The whole grid, not a sample. This is the one assertion that
        licenses the page to sum counts, so it is made 890 times."""
        targets = FuelTargets()
        race = alpine_legs[-1].end_seconds
        bounds = caffeine_bounds(
            alpine_products,
            spike_swallows(alpine_legs, alpine_dark, targets.caffeine_onset_min),
            targets,
        )
        checked = 0
        for leg, grid in zip(alpine_legs, alpine_grid):
            for credit in grid.station_carbs:
                at_credit = None
                for mix in grid.drink_mix:
                    at = replace(targets, station_carbs_g=credit,
                                 drink_mix_per_leg=mix)
                    for exact in (False, True):
                        fresh = solve_leg(
                            leg, alpine_products, at,
                            second_half=leg.start_seconds >= race / 2.0,
                            caffeine=bounds.get(leg.index, (0.0, 0.0)),
                            drink_mix=mix if exact else None,
                        )
                        assert grid.counts[key(credit, mix, exact)] == \
                            fresh.counts, (leg.index, credit, mix, exact)
                        at_credit = fresh.target_carbs
                        checked += 1
                assert grid.targets["{:.0f}".format(credit)] == at_credit
        assert checked == 780

    def test_the_rest_position_reproduces_the_plan_exactly(self, alpine_grid,
                                                          alpine_fuel):
        """The dials at rest are not an approximation of the report: they are
        the report. If this ever drifts, the page opens showing numbers that
        its own sliders disagree with."""
        t = alpine_fuel.targets
        for grid, lf in zip(alpine_grid, alpine_fuel.legs):
            credit = (t.station_carbs_g if lf.leg.start_station is not None
                      else 0.0)
            assert grid.counts[key(credit, t.drink_mix_per_leg)] == lf.counts
            assert grid.targets["{:.0f}".format(credit)] == lf.target_carbs

    def test_the_count_the_cap_chose_is_the_same_answer(self, alpine_grid,
                                                        alpine_products):
        """An exact count equal to the capped choice is the capped allocation,
        at every position. The capped optimum is feasible under the pin."""
        for grid in alpine_grid:
            for credit in grid.station_carbs:
                for mix in grid.drink_mix:
                    capped = grid.counts[key(credit, mix)]
                    carried = sum(n for p, n in zip(alpine_products, capped)
                                  if p.is_drink_mix)
                    assert grid.counts[key(credit, carried, True)] == capped

    def test_a_bigger_credit_never_asks_for_more_carbohydrate(self, alpine_grid):
        """Not a property of the solver -- a property of the credit. Food taken
        at a station is carbohydrate you did not carry, so the target can only
        fall."""
        for grid in alpine_grid:
            targets = [grid.targets["{:.0f}".format(c)]
                       for c in grid.station_carbs]
            assert all(b <= a + 1e-9 for a, b in zip(targets, targets[1:]))


class TestTicksArePerLeg:
    def test_a_legs_own_setting_adds_a_tick_to_that_leg_only(
        self, alpine_legs, alpine_products, alpine_dark
    ):
        """A credit of 35 g and a count of six saved against leg 3 add ticks
        to leg 3's dials and to nothing else. A slider that cannot return to
        the position the report opened at is a broken control."""
        targets = replace(FuelTargets(), station_carbs_g=40.0)
        grid = solve_grid(
            alpine_legs, alpine_products, targets, dark=alpine_dark,
            overrides={3: LegOverride(station_carbs_g=35.0, drink_mix=6)},
        )
        assert 35.0 in grid[2].station_carbs
        assert 6 in grid[2].drink_mix
        assert key(35.0, 6, exact=True) in grid[2].counts
        for g in grid[1:]:
            if g.leg_index != 3:
                assert g.station_carbs == STATION_CARBS_CHOICES
                assert g.drink_mix == DRINK_MIX_CHOICES

    def test_a_shelf_with_no_drink_mix_has_no_exact_positions(
        self, alpine_legs, alpine_products, alpine_dark
    ):
        """Without drink mix an exact count is zero, which is the capped
        answer, or an error. Solving it would be solving nothing twice."""
        shelf = [p for p in alpine_products if not p.is_drink_mix]
        grid = solve_grid(alpine_legs, shelf, FuelTargets(), dark=alpine_dark)
        assert not any("=" in k for g in grid for k in g.counts)


class TestThePayload:
    def test_it_carries_counts_and_never_a_price(self, alpine_grid, alpine_fuel):
        """The cost function lives in Python, in one place. If a weight penalty
        or a palatability term ever reached the page there would be two
        implementations of the same judgement, and they would diverge. The
        caffeine bounds and the cap do travel: they are numbers the solver was
        held to, not prices."""
        text = json.dumps(payload(alpine_grid, alpine_fuel))
        for forbidden in ("penalty", "weight_penalty", "max_gels",
                          "max_same_product", "cost", "miss"):
            assert forbidden not in text

    def test_each_product_carries_only_its_physical_columns(self, alpine_grid,
                                                           alpine_fuel):
        data = payload(alpine_grid, alpine_fuel)
        assert set(data["products"][0]) == {
            "name", "unit_g", "carbs_g", "kcal", "sodium_mg", "caffeine_mg",
            "ml_per_unit", "drink_mix", "category",
        }
        assert [p["drink_mix"] for p in data["products"]] == [
            p.is_drink_mix for p in alpine_fuel.products]

    def test_the_three_dials_arrive_with_their_values_and_rest(self, alpine_grid,
                                                              alpine_fuel):
        data = payload(alpine_grid, alpine_fuel)
        assert [d["key"] for d in data["dials"]] == [
            "station_carbs_g", "drink_mix_per_leg", "fluid_ml_per_hour"
        ]
        assert data["dials"][0]["rest"] == alpine_fuel.targets.station_carbs_g
        assert data["dials"][2]["values"] == list(FLUID_CHOICES)

    def test_only_two_dials_are_in_the_grid(self, alpine_grid, alpine_fuel):
        """Fluid moves no food. It changes what the sachets dissolve into and
        nothing else, so solving 13 more times for it would be 13 identical
        answers."""
        data = payload(alpine_grid, alpine_fuel)
        assert [d["in_grid"] for d in data["dials"]] == [True, True, False]

    def test_a_leg_carries_what_the_page_needs(self, alpine_grid, alpine_fuel):
        data = payload(alpine_grid, alpine_fuel)
        assert set(data["legs"][0]) == {
            "index", "name", "start_name", "credit", "hours", "start_km",
            "end_km", "caffeine", "set", "seconds", "distance_km", "ascent",
        }
        assert [leg["credit"] for leg in data["legs"]] == [False] + [True] * 7
        assert any(leg["caffeine"] == [100.0, 149.0] for leg in data["legs"])
        assert data["legs"][0]["set"] == {
            "credit": None, "mix": None, "nudges": []}

    def test_the_bands_and_the_cap_travel_with_it(self, alpine_grid, alpine_fuel):
        data = payload(alpine_grid, alpine_fuel)
        assert data["bands"]["sodium"] == list(alpine_fuel.targets.sodium_band)
        assert data["bands"]["fluid"] == list(alpine_fuel.targets.fluid_band)
        assert data["bands"]["caffeine_cap"] == \
            alpine_fuel.targets.caffeine_cap_mg

    def test_the_charted_series_are_pythons(self, sachet_fuel):
        """The page used to pick its own series with `carbs_g > 0`, which on
        a shelf carrying the sachet is five products where Python charts four.
        The fifth was the electrolyte sachet, written into the trace after the
        last bar -- the leg targets -- so any slider move replaced every target
        mark with a gram per sachet. Deciding what is charted is a judgement,
        and it now lives in one place."""
        # The series are chosen from the plan alone; no grid is needed to ask.
        data = payload((), sachet_fuel)
        names = [data["products"][i]["name"] for i in data["series"]]
        assert names == [p.name for p in sachet_fuel.carb_products]

    def test_the_shelf_can_tell_the_two_rules_apart(self, sachet_fuel):
        """The regression above is meaningful only on a shelf carrying a
        product with carbohydrate and none in the objective. The runner's own
        stopped being one when a capsule with no carbohydrate at all replaced
        the sachet, so the sachet is put back for the test."""
        charted = [p.name for p in sachet_fuel.carb_products]
        assert [p.name for p in sachet_fuel.products
                if p.carbs_g > 0 and p.name not in charted] == [
                    "Electrolyte sachet"]

    def test_it_is_small_enough_to_inline(self, alpine_grid, alpine_fuel):
        """A report that already carries Plotly can afford this. The bound is
        generous on purpose -- the point is that the payload is counts, so it
        grows with legs times ticks times products, not with anything the
        solver did."""
        text = json.dumps(payload(alpine_grid, alpine_fuel), separators=(",", ":"))
        assert len(text) < 64_000

    def test_every_position_is_reachable_by_the_key_the_page_builds(
        self, alpine_grid, alpine_fuel
    ):
        """The page builds `credit + 'x' + mix` for a leg under the masters
        and `credit + '=' + mix` for a leg set by hand, from each leg's own
        ticks."""
        data = payload(alpine_grid, alpine_fuel)
        for g in data["grids"]:
            for credit in g["station_carbs"]:
                for mix in g["drink_mix"]:
                    assert "{:.0f}x{:.0f}".format(credit, mix) in g["counts"]
                    assert "{:.0f}={:.0f}".format(credit, mix) in g["counts"]
                assert "{:.0f}".format(credit) in g["targets"]
