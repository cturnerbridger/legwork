"""The packing list CSV: the whole pack first, then what each leg eats."""
import csv
import io

import pytest

from legwork_ultra.gear import HAND, PACK, WORN, pack_weight_g
from legwork_ultra.packing import HEADER, hm, packing_csv


def rows(text):
    return list(csv.DictReader(io.StringIO(text)))


@pytest.fixture(scope="module")
def table(alpine_fuel, alpine_gear):
    return rows(packing_csv(alpine_fuel, alpine_gear))


class TestDurations:
    @pytest.mark.parametrize("seconds,expected", [
        (0, "0:00"), (59, "0:01"), (3600, "1:00"), (7500, "2:05"),
        (17040, "4:44"), (36000, "10:00"),
    ])
    def test_a_duration_is_hours_and_minutes(self, seconds, expected):
        assert hm(seconds) == expected


class TestThePackingList:
    def test_the_header_is_the_documented_columns(self, alpine_fuel, alpine_gear):
        first = packing_csv(alpine_fuel, alpine_gear).splitlines()[0]
        assert tuple(first.split(",")) == HEADER

    def test_the_pack_comes_before_any_leg(self, table):
        """It is a list to pack from, so the pack is what you read first."""
        sections = [r["section"] for r in table]
        first_leg = sections.index("leg")
        assert "pack total" in sections[:first_leg]
        assert "pack: food" in sections[:first_leg]

    def test_the_food_totals_are_the_whole_race(self, table, alpine_fuel):
        """There are no drop bags, so the pack holds every leg's food."""
        food = [r for r in table if r["section"] == "pack: food"
                and r["item"] != "All food"]
        for p in alpine_fuel.products:
            want = sum(lf.counts[alpine_fuel.products.index(p)]
                       for lf in alpine_fuel.legs)
            got = [int(r["units"]) for r in food if r["item"] == p.name]
            assert got == ([want] if want else []), p.name
        total = next(r for r in table if r["item"] == "All food")
        assert float(total["grams"]) == pytest.approx(
            alpine_fuel.total_weight_g, abs=0.1)

    def test_the_pack_total_is_food_plus_pack_gear(self, table, alpine_fuel,
                                                   alpine_gear):
        """The same number as the report's tile, so the two never disagree."""
        total = next(r for r in table if r["section"] == "pack total")
        assert float(total["grams"]) == pytest.approx(
            pack_weight_g(alpine_fuel.total_weight_g, alpine_gear), abs=0.1)

    def test_every_gear_item_is_listed_once_under_where_it_goes(
            self, table, alpine_gear):
        where = {"pack: gear": PACK, "worn": WORN, "in hand": HAND}
        listed = [(r["item"], where[r["section"]]) for r in table
                  if r["section"] in where]
        assert sorted(listed) == sorted(
            (item.name, item.carried) for item in alpine_gear.items)

    def test_every_leg_has_a_total_with_its_time_distance_and_climb(
            self, table, alpine_fuel):
        totals = [r for r in table if r["section"] == "leg total"]
        assert len(totals) == len(alpine_fuel.legs)
        for r, lf in zip(totals, alpine_fuel.legs):
            leg = lf.leg
            assert r["leg"] == str(leg.index)
            assert r["time"] == hm(leg.end_seconds - leg.start_seconds)
            assert r["km"] == "{:.1f}".format(leg.distance_km)
            assert r["climb_m"] == "{:.0f}".format(leg.ascent)
            assert int(r["units"]) == sum(lf.counts)

    def test_the_legs_add_up_to_the_pack(self, table):
        legs = sum(int(r["units"]) for r in table
                   if r["section"] == "leg total")
        food = next(r for r in table if r["item"] == "All food")
        assert legs == int(food["units"])

    def test_it_works_without_a_kit_list(self, alpine_fuel):
        """No gear file means food only; the pack total is then the food."""
        out = rows(packing_csv(alpine_fuel))
        assert not any(r["section"] in ("pack: gear", "worn", "in hand")
                       for r in out)
        total = next(r for r in out if r["section"] == "pack total")
        assert float(total["grams"]) == pytest.approx(
            alpine_fuel.total_weight_g, abs=0.1)
