"""The dial positions, round-tripped through CSV.

Two hard errors carry this module: an unrecognised key, and a name that matches
no gear item. Both could plausibly have been warnings. Both are errors because
the failure they prevent is silent -- a misspelt setting that changes nothing
while the runner believes it changed something, discovered in a shop.
"""
from __future__ import annotations

import textwrap

import pytest

from legwork_ultra.checkpoint import (
    Checkpoint,
    LegSetting,
    dumps,
    leg_overrides,
    load_checkpoint,
)
from legwork_ultra.nutrition import LegOverride


def write_cp(tmp_path, text, name="checkpoint.csv"):
    path = tmp_path / name
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


class TestLoading:
    def test_the_spec_example_loads(self, tmp_path):
        cp = load_checkpoint(write_cp(tmp_path, """\
            setting,value
            station_carbs_g,60
            drink_mix_per_leg,2
            fluid_ml_per_hour,500
            exclude_gear,Poles
        """))
        assert cp.station_carbs_g == 60.0
        assert cp.drink_mix_per_leg == 2
        assert cp.fluid_ml_per_hour == 500.0
        assert cp.exclude_gear == ("Poles",)

    def test_the_header_is_optional(self, tmp_path):
        """The runner may well open this in a spreadsheet, which will add one,
        or write it by hand, which will not."""
        cp = load_checkpoint(write_cp(tmp_path, "station_carbs_g,60\n"))
        assert cp.station_carbs_g == 60.0

    def test_an_absent_setting_stays_none_rather_than_defaulting(self,
                                                                tmp_path):
        """None means "the checkpoint is silent", which is what lets the CLI
        layer a built-in default underneath it."""
        cp = load_checkpoint(write_cp(tmp_path, "station_carbs_g,60\n"))
        assert cp.drink_mix_per_leg is None
        assert cp.fluid_ml_per_hour is None

    def test_several_exclusions_all_arrive(self, tmp_path):
        cp = load_checkpoint(write_cp(tmp_path, """\
            exclude_gear,Poles
            exclude_gear,Power bank
        """))
        assert cp.exclude_gear == ("Poles", "Power bank")

    def test_an_unrecognised_setting_is_an_error(self, tmp_path):
        """The lesson: a typo that silently does nothing is more expensive than
        a crash. Same reasoning as a named --nutrition that does not exist."""
        with pytest.raises(ValueError, match="statoin_carbs_g"):
            load_checkpoint(write_cp(tmp_path, "statoin_carbs_g,60\n"))

    def test_the_error_lists_what_it_would_have_accepted(self, tmp_path):
        with pytest.raises(ValueError, match="fluid_ml_per_hour"):
            load_checkpoint(write_cp(tmp_path, "fluid,500\n"))

    def test_a_scalar_set_twice_is_an_error(self, tmp_path):
        """Last-one-wins would be a coin toss over which line the runner meant."""
        with pytest.raises(ValueError, match="twice"):
            load_checkpoint(write_cp(tmp_path, """\
                station_carbs_g,60
                station_carbs_g,80
            """))

    def test_a_value_that_will_not_parse_names_the_line(self, tmp_path):
        with pytest.raises(ValueError, match="line 2"):
            load_checkpoint(write_cp(tmp_path, """\
                setting,value
                station_carbs_g,some
            """))

    def test_a_blank_line_is_skipped(self, tmp_path):
        cp = load_checkpoint(write_cp(tmp_path, "station_carbs_g,60\n\n"))
        assert cp.station_carbs_g == 60.0

    def test_a_row_with_no_value_is_an_error(self, tmp_path):
        with pytest.raises(ValueError, match="line 1"):
            load_checkpoint(write_cp(tmp_path, "station_carbs_g\n"))


class TestWriting:
    def test_it_round_trips(self, tmp_path):
        cp = Checkpoint(station_carbs_g=60.0, drink_mix_per_leg=3,
                        fluid_ml_per_hour=550.0,
                        exclude_gear=("Poles", "Power bank"))
        assert load_checkpoint(write_cp(tmp_path, dumps(cp))) == cp

    def test_the_format_is_the_one_the_page_writes(self):
        """The browser writes this file with a Blob, in JavaScript, so this
        string is the contract between the two. Keep them identical."""
        assert dumps(Checkpoint(station_carbs_g=60.0)) == (
            "setting,value\nstation_carbs_g,60\n"
        )

    def test_a_whole_number_is_written_without_a_point(self):
        """500.0 in a file the runner reads is noise."""
        assert "fluid_ml_per_hour,500\n" in dumps(
            Checkpoint(fluid_ml_per_hour=500.0))

    def test_silence_is_written_as_absence(self):
        assert dumps(Checkpoint()) == "setting,value\n"


class TestTheDialsProperty:
    def test_only_the_settings_that_were_named(self):
        cp = Checkpoint(station_carbs_g=60.0)
        assert cp.dials == {"station_carbs_g": 60.0}

    def test_gear_exclusions_are_not_dials(self):
        assert Checkpoint(exclude_gear=("Poles",)).dials == {}


#: The spec's example file, row for row, except that leg 7's nudge names the
#: capsule that has since replaced the electrolyte sachet on the shelf. The
#: runner's own case: four sachets on leg 1, one on leg 8, 80 g of pasta at
#: Prisigai, and one fewer electrolyte on leg 7.
SPEC_FILE = """\
    setting,value
    station_carbs_g,40
    drink_mix_per_leg,2
    fluid_ml_per_hour,500
    station_carbs_g.3,80
    drink_mix_per_leg.1,4
    drink_mix_per_leg.8,1
    nudge.7.Salt Capsule,-1
    exclude_gear,Trekking poles
    """


class TestPerLegRows:
    def test_the_spec_file_round_trips_byte_for_byte(self, tmp_path):
        """The page writes this text and Python reads it, then writes it
        again. Any drift between the two is a checkpoint that changes the
        plan when it is merely saved and reloaded."""
        cp = load_checkpoint(write_cp(tmp_path, SPEC_FILE))
        assert dumps(cp) == textwrap.dedent(SPEC_FILE)

    def test_a_dotted_row_is_read_as_the_leg_it_names(self, tmp_path):
        cp = load_checkpoint(write_cp(tmp_path, SPEC_FILE))
        assert cp.legs == (
            LegSetting(3, "station_carbs_g", 80.0),
            LegSetting(1, "drink_mix_per_leg", 4),
            LegSetting(8, "drink_mix_per_leg", 1),
            LegSetting(7, "nudge", -1, "Salt Capsule"),
        )

    def test_the_masters_are_untouched_by_the_rows_beneath_them(self,
                                                                 tmp_path):
        cp = load_checkpoint(write_cp(tmp_path, SPEC_FILE))
        assert cp.dials == {"station_carbs_g": 40.0, "drink_mix_per_leg": 2,
                            "fluid_ml_per_hour": 500.0}
        assert cp.exclude_gear == ("Trekking poles",)

    def test_a_per_leg_row_is_not_a_dial(self):
        """`dials` feeds the command-line layering, which knows nothing about
        legs. A per-leg row leaking into it would set a master."""
        cp = Checkpoint(legs=(LegSetting(3, "station_carbs_g", 80.0),))
        assert cp.dials == {}

    def test_the_line_is_not_part_of_what_was_set(self):
        """It is kept so a later error can name it, and nothing else."""
        assert LegSetting(3, "station_carbs_g", 80.0, line=5) == \
            LegSetting(3, "station_carbs_g", 80.0, line=9)

    def test_rows_are_written_masters_then_credits_then_counts_then_nudges(
        self
    ):
        """The order the page writes. Given scrambled, written sorted."""
        cp = Checkpoint(station_carbs_g=40.0, legs=(
            LegSetting(7, "nudge", -1, "Salt Capsule"),
            LegSetting(8, "drink_mix_per_leg", 1),
            LegSetting(3, "station_carbs_g", 80.0),
            LegSetting(1, "drink_mix_per_leg", 4),
        ))
        assert dumps(cp) == (
            "setting,value\nstation_carbs_g,40\nstation_carbs_g.3,80\n"
            "drink_mix_per_leg.1,4\ndrink_mix_per_leg.8,1\n"
            "nudge.7.Salt Capsule,-1\n"
        )

    def test_a_name_with_a_comma_is_quoted_and_survives(self, tmp_path):
        """Hula Hoops, mini pack is on the shelf. Unquoted, the comma would
        split the key into two columns and the value would be the words
        mini pack."""
        cp = Checkpoint(
            legs=(LegSetting(4, "nudge", -1, "Hula Hoops, mini pack"),),
            exclude_gear=('Bag "big", red',),
        )
        text = dumps(cp)
        assert '"nudge.4.Hula Hoops, mini pack",-1\n' in text
        assert 'exclude_gear,"Bag ""big"", red"\n' in text
        assert load_checkpoint(write_cp(tmp_path, text)) == cp

    def test_a_file_written_before_per_leg_rows_reads_as_it_always_did(
        self, tmp_path
    ):
        cp = load_checkpoint(write_cp(tmp_path, """\
            station_carbs_g,60
            drink_mix_per_leg,2
            """))
        assert cp.legs == ()


class TestTheShapeOfADottedKey:
    """What the file alone can check. Whether leg 12 exists, or whether the
    shelf carries a product called Tailwind, needs the course and the shelf,
    which `leg_overrides` is handed and the loader is not."""

    def test_a_nudge_must_name_a_product(self, tmp_path):
        with pytest.raises(ValueError, match="names no product; expected "
                                             "nudge.<leg>.<product>"):
            load_checkpoint(write_cp(tmp_path, "nudge.3,1\n"))

    def test_the_leg_must_be_a_number(self, tmp_path):
        with pytest.raises(ValueError,
                           match="names leg 'x', which is not a number"):
            load_checkpoint(write_cp(tmp_path, "station_carbs_g.x,80\n"))

    def test_a_leg_set_twice_is_an_error(self, tmp_path):
        with pytest.raises(ValueError, match="line 2: 'station_carbs_g.3' "
                                             "is set twice"):
            load_checkpoint(write_cp(tmp_path, """\
                station_carbs_g.3,80
                station_carbs_g.3,60
                """))

    def test_fluid_has_no_per_leg_row(self, tmp_path):
        """Fluid moves no food, so a per-leg rate would be nine controls
        that change one derived number. The error lists what is accepted."""
        with pytest.raises(ValueError, match=r"station_carbs_g\.<leg>"):
            load_checkpoint(write_cp(tmp_path, "fluid_ml_per_hour.3,400\n"))

    def test_a_count_must_be_a_whole_number(self, tmp_path):
        with pytest.raises(ValueError, match="is not a number"):
            load_checkpoint(write_cp(tmp_path, "drink_mix_per_leg.3,1.5\n"))


class TestLegOverrides:
    def test_the_spec_file_becomes_four_legs_set(self, tmp_path, alpine_legs,
                                                 alpine_products):
        cp = load_checkpoint(write_cp(tmp_path, SPEC_FILE))
        electrolyte_out = tuple(
            -1 if p.name == "Salt Capsule" else 0 for p in alpine_products)
        assert leg_overrides(cp, alpine_legs, alpine_products) == {
            1: LegOverride(drink_mix=4),
            3: LegOverride(station_carbs_g=80.0),
            7: LegOverride(nudges=electrolyte_out),
            8: LegOverride(drink_mix=1),
        }

    def test_a_file_with_no_dotted_rows_sets_no_leg(self, tmp_path, alpine_legs,
                                                    alpine_products):
        cp = load_checkpoint(write_cp(tmp_path, "station_carbs_g,60\n"))
        assert leg_overrides(cp, alpine_legs, alpine_products) == {}

    def test_a_leg_the_course_does_not_have(self, tmp_path, alpine_legs,
                                            alpine_products):
        cp = load_checkpoint(write_cp(tmp_path, "station_carbs_g.12,80\n"))
        with pytest.raises(ValueError, match="checkpoint.csv line 1: "
                                             "station_carbs_g.12 names leg 12, "
                                             "which does not exist"):
            leg_overrides(cp, alpine_legs, alpine_products)

    def test_a_credit_on_a_leg_with_no_station_behind_it(
        self, tmp_path, alpine_legs, alpine_products
    ):
        """Leg 1 starts on a start line. A credit there would be food nobody
        hands you, subtracted from what you carry."""
        cp = load_checkpoint(write_cp(tmp_path, "station_carbs_g.1,20\n"))
        with pytest.raises(ValueError, match="where there is nothing to eat"):
            leg_overrides(cp, alpine_legs, alpine_products)

    def test_a_negative_count(self, tmp_path, alpine_legs, alpine_products):
        cp = load_checkpoint(write_cp(tmp_path, "drink_mix_per_leg.2,-1\n"))
        with pytest.raises(ValueError, match="a count cannot be negative"):
            leg_overrides(cp, alpine_legs, alpine_products)

    def test_a_count_on_a_shelf_with_no_drink_mix(self, tmp_path, alpine_legs,
                                                  alpine_products):
        shelf = [p for p in alpine_products if not p.is_drink_mix]
        cp = load_checkpoint(write_cp(tmp_path, "drink_mix_per_leg.2,1\n"))
        with pytest.raises(ValueError, match="shelf carries no drink mix"):
            leg_overrides(cp, alpine_legs, shelf)

    def test_zero_on_a_shelf_with_no_drink_mix_is_simply_true(
        self, tmp_path, alpine_legs, alpine_products
    ):
        shelf = [p for p in alpine_products if not p.is_drink_mix]
        cp = load_checkpoint(write_cp(tmp_path, "drink_mix_per_leg.2,0\n"))
        assert leg_overrides(cp, alpine_legs, shelf) == {
            2: LegOverride(drink_mix=0)}

    def test_a_product_that_is_not_on_the_shelf(self, tmp_path, alpine_legs,
                                                alpine_products):
        cp = load_checkpoint(write_cp(tmp_path, "nudge.3.Hula Hoop,1\n"))
        with pytest.raises(ValueError, match="'Hula Hoop' is not on the shelf; "
                                             "expected one of"):
            leg_overrides(cp, alpine_legs, alpine_products)

    def test_drink_mix_is_counted_and_never_nudged(self, tmp_path, alpine_legs,
                                                   alpine_products):
        """Two ways to say the same thing would disagree the first time both
        were used. The error names the row that does the job."""
        cp = load_checkpoint(write_cp(
            tmp_path, "nudge.3.Isotonic Drink Mix,1\n"))
        with pytest.raises(ValueError,
                           match="set it with drink_mix_per_leg.3"):
            leg_overrides(cp, alpine_legs, alpine_products)
