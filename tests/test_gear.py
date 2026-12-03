"""The gear list and the one number it exists to produce.

Pack weight is a sum with an exclusion in it, and the exclusion is the claim:
fluid is not carried at race scale, and what is worn or in your hand is not on
your back. A test that only checked the addition would miss the point.
"""
from __future__ import annotations

import textwrap

import pytest

from legwork_ultra.gear import (
    CARRIED,
    CARRIED_ALIASES,
    HAND,
    PACK,
    WORN,
    GearItem,
    GearList,
    load_gear,
    pack_weight_g,
)

GOOD = """\
    item,grams,carried,mandatory
    Waterproof jacket,280,pack,yes
    Poles,480,hand,no
    Head torch,95,pack,yes
    Shoes,580,worn,yes
"""


def write_gear(tmp_path, text, name="gear.csv"):
    path = tmp_path / name
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


class TestLoadingGear:
    def test_a_row_becomes_an_item(self, tmp_path):
        gear = load_gear(write_gear(tmp_path, GOOD))
        assert isinstance(gear, GearList)
        assert len(gear) == 4
        assert gear.items[0] == GearItem("Waterproof jacket", 280.0, PACK, True)

    def test_the_order_of_the_file_survives(self, tmp_path):
        """The runner wrote the list in an order that means something to them --
        by where it lives in the vest, usually -- and nothing here improves on
        it."""
        gear = load_gear(write_gear(tmp_path, GOOD))
        assert [i.name for i in gear] == [
            "Waterproof jacket", "Poles", "Head torch", "Shoes"
        ]

    def test_an_empty_file_is_an_error(self, tmp_path):
        with pytest.raises(ValueError, match="no gear"):
            load_gear(write_gear(tmp_path, "item,grams,carried,mandatory\n"))

    def test_a_missing_column_names_itself(self, tmp_path):
        """The failure mode to avoid is a KeyError from inside a parser: it
        names a dictionary key, not the file the runner has to fix."""
        with pytest.raises(ValueError, match="missing required column"):
            load_gear(write_gear(tmp_path, """\
                item,grams,carried
                Poles,480,hand
            """))

    def test_an_unnamed_item_is_an_error(self, tmp_path):
        with pytest.raises(ValueError, match="line 2"):
            load_gear(write_gear(tmp_path, """\
                item,grams,carried,mandatory
                ,480,hand,no
            """))

    def test_grams_that_will_not_parse_names_the_line(self, tmp_path):
        with pytest.raises(ValueError, match="line 2: grams"):
            load_gear(write_gear(tmp_path, """\
                item,grams,carried,mandatory
                Poles,heavy,hand,no
            """))

    def test_a_weightless_item_is_an_error(self, tmp_path):
        """A zero would sum silently. Something you carry weighs something, and
        a blank cell is likelier than a truly weightless object."""
        with pytest.raises(ValueError, match="must be positive"):
            load_gear(write_gear(tmp_path, """\
                item,grams,carried,mandatory
                Race number,0,pack,yes
            """))

    def test_two_items_with_one_name_is_an_error(self, tmp_path):
        """`exclude_gear` in the checkpoint matches this column exactly, so a
        duplicate name makes an exclusion ambiguous. Number them instead."""
        with pytest.raises(ValueError, match="twice"):
            load_gear(write_gear(tmp_path, """\
                item,grams,carried,mandatory
                Soft flask,45,pack,yes
                Soft flask,45,pack,yes
            """))


class TestTheCarriedColumn:
    def test_the_three_places_something_can_be(self):
        assert CARRIED == (PACK, WORN, HAND)

    @pytest.mark.parametrize("spelling,expected", [
        ("pack", PACK), ("Pack", PACK), ("vest", PACK), ("bag", PACK),
        ("rucksack", PACK), ("back", PACK),
        ("worn", WORN), ("wearing", WORN), ("on", WORN), ("body", WORN),
        ("hand", HAND), ("hands", HAND), ("held", HAND), ("poles", HAND),
    ])
    def test_a_spelling_the_table_knows(self, tmp_path, spelling, expected):
        """Widened by a lookup table, exactly as CAPABILITY_ALIASES is. A new
        spelling goes in the table; it never becomes a branch."""
        gear = load_gear(write_gear(tmp_path, """\
            item,grams,carried,mandatory
            Thing,100,{},yes
        """.format(spelling)))
        assert gear.items[0].carried == expected

    def test_an_unknown_spelling_is_an_error_that_lists_the_known_ones(
        self, tmp_path
    ):
        with pytest.raises(ValueError, match="pocket"):
            load_gear(write_gear(tmp_path, """\
                item,grams,carried,mandatory
                Gel,40,pocket,no
            """))

    def test_every_alias_maps_to_a_real_place(self):
        assert set(CARRIED_ALIASES.values()) <= set(CARRIED)

    @pytest.mark.parametrize("spelling,expected", [
        ("yes", True), ("y", True), ("true", True), ("1", True), ("YES", True),
        ("no", False), ("n", False), ("false", False), ("0", False),
    ])
    def test_mandatory_reads_the_usual_spellings(self, tmp_path, spelling,
                                                 expected):
        gear = load_gear(write_gear(tmp_path, """\
            item,grams,carried,mandatory
            Thing,100,pack,{}
        """.format(spelling)))
        assert gear.items[0].mandatory is expected

    def test_an_unreadable_mandatory_cell_is_an_error(self, tmp_path):
        with pytest.raises(ValueError, match="mandatory"):
            load_gear(write_gear(tmp_path, """\
                item,grams,carried,mandatory
                Thing,100,pack,probably
            """))


class TestWeights:
    @pytest.fixture
    def gear(self, tmp_path):
        return load_gear(write_gear(tmp_path, GOOD))

    def test_the_total_is_everything_on_the_list(self, gear):
        assert gear.total_g == pytest.approx(280 + 480 + 95 + 580)

    def test_each_place_sums_on_its_own(self, gear):
        assert gear.pack_g == pytest.approx(375)
        assert gear.hand_g == pytest.approx(480)
        assert gear.worn_g == pytest.approx(580)

    def test_the_three_places_add_up_to_the_total(self, gear):
        assert gear.pack_g + gear.worn_g + gear.hand_g == pytest.approx(
            gear.total_g
        )

    def test_mandatory_and_optional_partition_the_list(self, gear):
        """`mandatory` exists so it is obvious at a glance which grams are
        arguable."""
        assert gear.mandatory_g == pytest.approx(280 + 95 + 580)
        assert gear.optional_g == pytest.approx(480)
        assert gear.mandatory_g + gear.optional_g == pytest.approx(gear.total_g)

    def test_a_group_keeps_the_files_order(self, gear):
        assert [i.name for i in gear.group(PACK)] == [
            "Waterproof jacket", "Head torch"
        ]

    def test_an_empty_group_is_empty_rather_than_absent(self, tmp_path):
        gear = load_gear(write_gear(tmp_path, """\
            item,grams,carried,mandatory
            Thing,100,pack,yes
        """))
        assert gear.group(HAND) == ()
        assert gear.hand_g == 0.0


class TestExcluding:
    @pytest.fixture
    def gear(self, tmp_path):
        return load_gear(write_gear(tmp_path, GOOD))

    def test_an_excluded_item_leaves_the_list_and_the_weight(self, gear):
        lighter = gear.excluding(["Poles"])
        assert len(lighter) == 3
        assert lighter.total_g == pytest.approx(gear.total_g - 480)

    def test_excluding_nothing_gives_the_same_weights(self, gear):
        assert gear.excluding([]).total_g == pytest.approx(gear.total_g)

    def test_a_name_that_matches_nothing_is_an_error(self, gear):
        """Same reasoning as an unrecognised checkpoint key and a named
        `--nutrition` that does not exist: a typo that silently changes nothing
        costs an afternoon."""
        with pytest.raises(ValueError, match="Polls"):
            gear.excluding(["Polls"])

    def test_the_original_is_untouched(self, gear):
        gear.excluding(["Poles"])
        assert len(gear) == 4


class TestPackWeight:
    @pytest.fixture
    def gear(self, tmp_path):
        return load_gear(write_gear(tmp_path, GOOD))

    def test_it_is_the_food_plus_what_is_in_the_pack(self, gear):
        assert pack_weight_g(2566.0, gear) == pytest.approx(2566.0 + 375)

    def test_worn_and_in_hand_are_excluded(self, gear):
        """The exclusion is the whole claim the number makes. Poles are in your
        hands and shoes are on your feet; neither is on your back."""
        assert pack_weight_g(0.0, gear) == pytest.approx(gear.pack_g)
        assert pack_weight_g(0.0, gear) < gear.total_g

    def test_no_gear_list_means_the_food_alone(self, gear):
        assert pack_weight_g(2566.0, None) == pytest.approx(2566.0)

    def test_fluid_is_nowhere_in_it(self, gear):
        """There is no fluid parameter, and that is deliberate rather than
        missing: with eight refill points no race-scale volume is ever carried,
        and folding a litre in would inflate a figure meant to be quotable."""
        import inspect

        assert set(inspect.signature(pack_weight_g).parameters) == {
            "food_g", "gear"
        }
