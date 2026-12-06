"""The command line: argument handling and end-to-end runs."""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
import shutil
from pathlib import Path

import pytest

from legwork_ultra import cli
from legwork_ultra.checkpoint import Checkpoint
from legwork_ultra.cli import (
    DEFAULT_CROSSCHECK,
    DEFAULT_HOURS,
    DEFAULT_OUT,
    DIAL_DEFAULTS,
    NO_HANDOVER,
    find_crosscheck,
    find_gear,
    find_gpx,
    find_nutrition,
    find_weather,
    main,
    parse_args,
    resolve_dials,
)
from legwork_ultra.conditions import course_weather
from legwork_ultra.pacing import FatigueCurve
from legwork_ultra.thermal import STANDARD_LAPSE_C_PER_KM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RACE_START = "2026-09-25T08:00"


class TestFindGpx:
    def test_finds_the_only_gpx(self, tmp_path):
        (tmp_path / "course.gpx").write_text("<gpx/>", encoding="utf-8")
        assert find_gpx(tmp_path).name == "course.gpx"

    def test_ignores_other_files(self, tmp_path):
        (tmp_path / "course.gpx").write_text("<gpx/>", encoding="utf-8")
        (tmp_path / "results.csv").write_text("a,b", encoding="utf-8")
        assert find_gpx(tmp_path).name == "course.gpx"

    def test_errors_when_there_is_none(self, tmp_path):
        with pytest.raises(SystemExit, match="no .gpx"):
            find_gpx(tmp_path)

    def test_errors_rather_than_guessing_between_several(self, tmp_path):
        """Picking one would silently plan the wrong race."""
        for name in ("a.gpx", "b.gpx"):
            (tmp_path / name).write_text("<gpx/>", encoding="utf-8")
        with pytest.raises(SystemExit) as excinfo:
            find_gpx(tmp_path)
        assert "a.gpx" in str(excinfo.value)
        assert "b.gpx" in str(excinfo.value)


class TestParseArgs:
    def test_unprovided_race_options_arrive_as_none_for_layering(self):
        args = parse_args([])
        assert args.hours is None
        assert args.start is None
        assert args.out is None
        assert args.tz is None
        assert args.gpx is None
        assert args.lapse_rate is None
        assert not args.quiet
        assert args.mobile is None
        assert not args.no_mobile

    def test_neutral_module_defaults(self):
        assert DEFAULT_OUT == "race-plan.html"
        assert DEFAULT_HOURS == 22.0

    def test_hours_is_a_float(self):
        assert parse_args(["--hours", "18.5"]).hours == 18.5

    def test_paths_come_back_as_paths(self):
        args = parse_args(["--gpx", "x.gpx", "--out", "y.html",
                           "--results-dir", "data"])
        assert args.gpx == Path("x.gpx")
        assert args.out == Path("y.html")
        assert args.results_dir == Path("data")

    def test_tz_is_a_float_when_passed(self):
        assert parse_args(["--tz", "-7"]).tz == -7.0

    def test_quiet_is_a_flag(self):
        assert parse_args(["--quiet"]).quiet

    def test_weather_argument_parsed(self):
        args = parse_args(["--weather", "custom_weather.md"])
        assert args.weather == Path("custom_weather.md")

    def test_mobile_arguments_parsed(self):
        assert parse_args(["--no-mobile"]).no_mobile
        assert parse_args(["--mobile"]).mobile == Path("")
        assert parse_args(["--mobile", "custom.html"]).mobile == Path("custom.html")

    def test_an_unknown_flag_is_rejected(self):
        with pytest.raises(SystemExit):
            parse_args(["--pace", "fast"])

    def test_missing_start_without_race_toml_errors(self, tmp_path, alpine_gpx_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(SystemExit, match="no start time"):
            main(["--gpx", str(alpine_gpx_path)])


class TestFindWeather:
    def test_named_and_missing_is_an_error(self, tmp_path):
        with pytest.raises(SystemExit, match="no weather forecast"):
            find_weather(tmp_path / "nope.md", tmp_path)

    def test_named_and_present_is_returned(self, tmp_path):
        w = tmp_path / "custom.md"
        w.write_text("forecast", encoding="utf-8")
        assert find_weather(w, tmp_path) == w

    def test_default_found_when_present(self, tmp_path):
        w = tmp_path / "windguru_forecast.md"
        w.write_text("forecast", encoding="utf-8")
        assert find_weather(None, tmp_path) == w

    def test_default_none_when_absent(self, tmp_path):
        assert find_weather(None, tmp_path) is None


@pytest.fixture(scope="module")
def course_gpx(alpine_gpx_path):
    return alpine_gpx_path


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory, alpine_gpx_path):
    """Isolated working directory holding the synthetic GPX (no race.toml)."""
    d = tmp_path_factory.mktemp("run")
    shutil.copy(alpine_gpx_path, d / "course.gpx")
    return d


class TestMain:
    def test_writes_a_report_and_returns_zero(self, run_dir, capsys):
        out = run_dir / "report.html"
        code = main(["--gpx", str(run_dir / "course.gpx"),
                     "--start", RACE_START, "--tz", "2",
                     "--results-dir", str(run_dir), "--out", str(out)])
        assert code == 0
        assert out.exists()
        assert out.stat().st_size > 4_000_000

    def test_the_summary_states_the_clock(self, run_dir, capsys):
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir),
              "--out", str(run_dir / "s.html")])
        printed = capsys.readouterr().out
        assert "22.0 h, 22 segments" in printed
        assert "start Fri 25 Sep 08:00" in printed
        assert "finish Sat 26 Sep 06:00" in printed
        assert "sunrise" in printed and "darkness" in printed

    def test_quiet_prints_nothing(self, run_dir, capsys):
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir),
              "--out", str(run_dir / "q.html"), "--quiet"])
        assert capsys.readouterr().out == ""

    def test_a_different_target_changes_the_plan(self, run_dir):
        """The hours argument is the scale, not a label on a fixed plan."""
        from legwork_ultra.pacing import build_plan
        from legwork_ultra.route import Route

        route = Route.from_gpx(run_dir / "course.gpx")
        start = dt.datetime.fromisoformat(RACE_START)
        fast = build_plan(route, target_hours=18.0, start_time=start)
        slow = build_plan(route, target_hours=26.0, start_time=start)
        assert len(fast.segments) == 18
        assert len(slow.segments) == 26
        assert fast.segments[0].end_km > slow.segments[0].end_km

    def test_it_runs_without_any_results_csv(self, tmp_path, run_dir, monkeypatch):
        """The field charts are a bonus; the plan must not depend on them."""
        bare = tmp_path / "bare"
        bare.mkdir()
        shutil.copy(run_dir / "course.gpx", bare / "course.gpx")
        monkeypatch.chdir(bare)
        out = bare / "report.html"
        assert main(["--gpx", str(bare / "course.gpx"),
                     "--start", RACE_START, "--tz", "2",
                     "--results-dir", str(bare), "--out", str(out),
                     "--quiet"]) == 0
        assert out.exists()

    def test_module_entry_point_calls_main(self):
        source = (PROJECT_ROOT / "legwork_ultra" / "__main__.py").read_text(encoding="utf-8")
        assert "main" in source
        assert cli.main is not None


class TestFuellingArguments:
    def test_the_defaults_are_the_design_numbers(self):
        args = parse_args([])
        assert args.nutrition is None
        assert args.carbs_per_hour == 75.0
        assert args.caffeine_cap == 400.0
        assert args.caffeine_spike_mg == 100.0
        assert args.caffeine_onset_min == 45.0

    def test_the_per_leg_caffeine_flag_is_gone(self):
        with pytest.raises(SystemExit):
            parse_args(["--caffeine-per-leg", "2"])

    def test_every_one_of_them_is_overridable(self):
        args = parse_args(["--nutrition", "food.csv", "--carbs-per-hour", "90",
                            "--drink-mix-per-leg", "3", "--caffeine-cap", "200",
                            "--caffeine-spike-mg", "50",
                            "--caffeine-onset-min", "30"])
        assert args.nutrition == Path("food.csv")
        assert args.carbs_per_hour == 90.0
        assert args.drink_mix_per_leg == 3
        assert args.caffeine_cap == 200.0
        assert args.caffeine_spike_mg == 50.0
        assert args.caffeine_onset_min == 30.0

    def test_an_unnamed_dial_arrives_as_none_at_the_parser(self):
        args = parse_args([])
        assert args.station_carbs is None
        assert args.fluid is None
        assert args.drink_mix_per_leg is None

    def test_the_design_defaults_survive_one_layer_down(self):
        assert DIAL_DEFAULTS == {"station_carbs_g": 0.0,
                                 "drink_mix_per_leg": 2,
                                 "fluid_ml_per_hour": 500.0}

    def test_the_two_new_dials_are_overridable(self):
        args = parse_args(["--station-carbs", "60", "--fluid", "750"])
        assert args.station_carbs == 60.0
        assert args.fluid == 750.0

    def test_they_reach_the_targets_object_unchanged(
        self, run_dir, products_csv_path, capsys, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir),
              "--nutrition", str(products_csv_path),
              "--carbs-per-hour", "60", "--caffeine-cap", "0",
              "--out", str(run_dir / "t.html")])
        printed = capsys.readouterr().out
        assert "0 of 0 mg" in printed
        assert "of 1,320 target" in printed


class TestFindNutrition:
    def test_finds_the_default_in_the_working_directory(self, tmp_path):
        (tmp_path / "nutrition.csv").write_text("name", encoding="utf-8")
        assert find_nutrition(None, tmp_path).name == "nutrition.csv"

    def test_no_table_is_not_an_error(self, tmp_path):
        assert find_nutrition(None, tmp_path) is None

    def test_a_named_file_that_is_missing_is_an_error(self, tmp_path):
        with pytest.raises(SystemExit, match="no product table"):
            find_nutrition(tmp_path / "typo.csv", tmp_path)

    def test_a_named_file_wins_over_the_default(self, tmp_path):
        (tmp_path / "nutrition.csv").write_text("name", encoding="utf-8")
        named = tmp_path / "other.csv"
        named.write_text("name", encoding="utf-8")
        assert find_nutrition(named, tmp_path) == named


class TestFuellingEndToEnd:
    def test_the_summary_states_the_stations_and_the_fuel(
        self, run_dir, products_csv_path, capsys, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir),
              "--nutrition", str(products_csv_path),
              "--out", str(run_dir / "f.html")])
        printed = capsys.readouterr().out
        assert "9 waypoints" in printed
        assert "food legs" in printed
        assert "all carried from the start" in printed
        assert "drop bags" not in printed
        assert "Caffeine   2 spikes" in printed
        assert "Fri 19:06" in printed
        assert "Sodium" in printed

    def test_the_summary_states_the_fluid_and_the_credit(
        self, run_dir, products_csv_path, capsys, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir),
              "--nutrition", str(products_csv_path),
              "--out", str(run_dir / "fl.html")])
        printed = capsys.readouterr().out
        assert "Fluid      500 ml/h" in printed
        assert "over-concentrated" in printed
        assert "Credit     0 g" in printed

    def test_the_summary_is_ascii(
        self, run_dir, products_csv_path, capsys, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir),
              "--nutrition", str(products_csv_path),
              "--out", str(run_dir / "a.html")])
        printed = capsys.readouterr().out
        assert printed
        printed.encode("ascii")

    def test_the_report_carries_the_fuelling_cards(
        self, run_dir, products_csv_path, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        out = run_dir / "cards.html"
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir),
              "--nutrition", str(products_csv_path),
              "--out", str(out), "--quiet"])
        html = out.read_text(encoding="utf-8")
        for needle in ("<h2>Aid stations</h2>", "What is on the shelf",
                       "What leaves the start line", "id=fig-fuel>",
                       "id=fig-sodium>"):
            present = needle in html
            assert present, needle

    def test_it_writes_the_packing_list_beside_the_report(
        self, run_dir, products_csv_path, gear_csv_path, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        out = run_dir / "pk.html"
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir),
              "--nutrition", str(products_csv_path),
              "--gear", str(gear_csv_path),
              "--out", str(out), "--no-mobile", "--quiet"])
        lines = (run_dir / "pk-packing.csv").read_text(
            encoding="utf-8").splitlines()
        assert lines[0].startswith("section,leg,from,to,time,km,climb_m")
        assert any(line.startswith("pack total,") for line in lines)

    def test_it_runs_with_no_product_table_at_all(self, tmp_path, run_dir,
                                                  monkeypatch):
        bare = tmp_path / "nofood"
        bare.mkdir()
        shutil.copy(run_dir / "course.gpx", bare / "course.gpx")
        monkeypatch.chdir(bare)
        out = bare / "report.html"
        assert main(["--gpx", str(bare / "course.gpx"),
                     "--start", RACE_START, "--tz", "2",
                     "--results-dir", str(bare), "--out", str(out),
                     "--quiet"]) == 0
        html = out.read_text(encoding="utf-8")
        for needle in ("What is on the shelf", "id=fig-fuel>"):
            present = needle in html
            assert not present, needle

    def test_the_stations_are_read_even_with_no_product_table(
        self, tmp_path, run_dir, monkeypatch, capsys
    ):
        bare = tmp_path / "stationsonly"
        bare.mkdir()
        shutil.copy(run_dir / "course.gpx", bare / "course.gpx")
        monkeypatch.chdir(bare)
        main(["--gpx", str(bare / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(bare),
              "--out", str(bare / "s.html")])
        printed = capsys.readouterr().out
        assert "9 waypoints" in printed
        assert "Fuel " not in printed

    def test_the_flag_puts_the_drop_bags_back(
        self, run_dir, products_csv_path, capsys, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir),
              "--nutrition", str(products_csv_path),
              "--drop-bags", "--out", str(run_dir / "bags.html")])
        printed = capsys.readouterr().out
        assert "5 drop bags" in printed
        assert "all carried from the start" not in printed


class TestDropBagsAreOptIn:
    def test_the_default_is_to_carry_everything(self):
        assert parse_args([]).drop_bags is False

    def test_the_flag_turns_them_back_on(self):
        assert parse_args(["--drop-bags"]).drop_bags is True

    def test_the_sentinel_is_a_capability_no_station_can_carry(
        self, alpine_stations
    ):
        from legwork_ultra.aidstations import CAPABILITY_ALIASES

        assert not any(st.has(NO_HANDOVER) for st in alpine_stations)
        assert NO_HANDOVER not in CAPABILITY_ALIASES.values()

    def test_one_load_leaves_the_start_line_by_default(
        self, alpine_route, alpine_plan, alpine_stations, alpine_dark
    ):
        from legwork_ultra.aidstations import derive_legs

        legs = derive_legs(alpine_route, alpine_stations, NO_HANDOVER,
                           plan=alpine_plan, dark=alpine_dark)
        assert len(legs) == 1
        assert legs[0].start_km == 0.0


class TestFindGear:
    def test_finds_the_default_in_the_working_directory(self, tmp_path):
        (tmp_path / "gear.csv").write_text("item", encoding="utf-8")
        assert find_gear(None, tmp_path).name == "gear.csv"

    def test_no_gear_list_is_not_an_error(self, tmp_path):
        assert find_gear(None, tmp_path) is None

    def test_a_named_file_that_is_missing_is_an_error(self, tmp_path):
        with pytest.raises(SystemExit, match="no gear list"):
            find_gear(tmp_path / "typo.csv", tmp_path)

    def test_a_named_file_wins_over_the_default(self, tmp_path):
        (tmp_path / "gear.csv").write_text("item", encoding="utf-8")
        named = tmp_path / "kit.csv"
        named.write_text("item", encoding="utf-8")
        assert find_gear(named, tmp_path) == named


class TestGearEndToEnd:
    def test_the_summary_states_the_kit_and_the_pack_weight(
        self, run_dir, products_csv_path, gear_csv_path, capsys, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir),
              "--nutrition", str(products_csv_path),
              "--gear", str(gear_csv_path),
              "--out", str(run_dir / "g.html")])
        printed = capsys.readouterr().out
        assert "Gear " in printed
        assert "Pack " in printed
        assert "fluid excluded" in printed

    def test_the_gear_summary_is_ascii(
        self, run_dir, products_csv_path, gear_csv_path, capsys, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir),
              "--nutrition", str(products_csv_path),
              "--gear", str(gear_csv_path),
              "--out", str(run_dir / "ga.html")])
        printed = capsys.readouterr().out
        assert printed
        printed.encode("ascii")

    def test_it_runs_with_no_gear_list_at_all(
        self, tmp_path, run_dir, products_csv_path, capsys, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir),
              "--nutrition", str(products_csv_path),
              "--out", str(run_dir / "ng.html")])
        printed = capsys.readouterr().out
        assert "Gear " not in printed
        assert "Fuel " in printed

    def test_the_pack_weight_is_the_food_plus_the_pack_gear(
        self, run_dir, products_csv_path, gear_csv_path, capsys, alpine_fuel,
        monkeypatch, tmp_path
    ):
        from legwork_ultra.gear import load_gear, pack_weight_g

        monkeypatch.chdir(tmp_path)
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir),
              "--nutrition", str(products_csv_path),
              "--gear", str(gear_csv_path),
              "--out", str(run_dir / "pw.html")])
        printed = capsys.readouterr().out
        gear = load_gear(gear_csv_path)
        assert "{:.2f} kg".format(
            pack_weight_g(alpine_fuel.total_weight_g, gear) / 1000.0) in printed


class TestResolvingTheDials:
    @staticmethod
    def args(**kwargs):
        from argparse import Namespace

        base = dict(station_carbs=None, drink_mix_per_leg=None, fluid=None)
        base.update(kwargs)
        return Namespace(**base)

    def test_nothing_named_gives_the_built_in_defaults(self):
        assert resolve_dials(self.args(), None) == DIAL_DEFAULTS

    def test_a_checkpoint_beats_the_built_in_default(self):
        cp = Checkpoint(station_carbs_g=60.0)
        assert resolve_dials(self.args(), cp)["station_carbs_g"] == 60.0

    def test_an_explicit_flag_beats_the_checkpoint(self):
        cp = Checkpoint(station_carbs_g=60.0)
        assert resolve_dials(
            self.args(station_carbs=90.0), cp)["station_carbs_g"] == 90.0

    def test_a_checkpoints_silence_does_not_erase_a_default(self):
        cp = Checkpoint(station_carbs_g=60.0)
        assert resolve_dials(self.args(), cp)["drink_mix_per_leg"] == \
            DIAL_DEFAULTS["drink_mix_per_leg"]

    def test_a_flag_set_to_zero_still_counts_as_set(self):
        cp = Checkpoint(station_carbs_g=60.0)
        assert resolve_dials(
            self.args(station_carbs=0.0), cp)["station_carbs_g"] == 0.0


class TestCheckpointEndToEnd:
    def test_a_checkpoint_moves_the_plan(
        self, run_dir, products_csv_path, capsys, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        cp = tmp_path / "cp.csv"
        cp.write_text("setting,value\nstation_carbs_g,80\n", encoding="utf-8")
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir),
              "--nutrition", str(products_csv_path),
              "--checkpoint", str(cp),
              "--out", str(run_dir / "cp.html")])
        printed = capsys.readouterr().out
        assert "80 g" in printed

    def test_it_excludes_the_gear_it_names(
        self, run_dir, products_csv_path, gear_csv_path, capsys, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        cp = tmp_path / "cp.csv"
        cp.write_text("exclude_gear,Trekking poles\n", encoding="utf-8")
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir),
              "--nutrition", str(products_csv_path),
              "--gear", str(gear_csv_path),
              "--checkpoint", str(cp),
              "--out", str(run_dir / "cpg.html")])
        printed = capsys.readouterr().out
        assert "19 items" in printed
        assert "0 g in hand" in printed

    def test_a_name_that_matches_no_gear_item_stops_the_run(
        self, run_dir, products_csv_path, gear_csv_path, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        cp = tmp_path / "cp.csv"
        cp.write_text("exclude_gear,Polls\n", encoding="utf-8")
        with pytest.raises(SystemExit, match="Polls"):
            main(["--gpx", str(run_dir / "course.gpx"),
                  "--start", RACE_START, "--tz", "2",
                  "--results-dir", str(run_dir),
                  "--nutrition", str(products_csv_path),
                  "--gear", str(gear_csv_path),
                  "--checkpoint", str(cp),
                  "--out", str(run_dir / "bad.html")])

    def test_a_named_checkpoint_that_is_missing_is_an_error(self, run_dir, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(SystemExit, match="no checkpoint"):
            main(["--gpx", str(run_dir / "course.gpx"),
                  "--start", RACE_START, "--tz", "2",
                  "--results-dir", str(run_dir),
                  "--checkpoint", str(tmp_path / "nope.csv"),
                  "--out", str(run_dir / "nope.html")])

    def test_the_summary_names_the_dial_positions(
        self, run_dir, products_csv_path, capsys, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir),
              "--nutrition", str(products_csv_path),
              "--out", str(run_dir / "d.html")])
        printed = capsys.readouterr().out
        assert "Dials " in printed
        printed.encode("ascii")

    def test_a_per_leg_row_is_named_in_the_summary(
        self, run_dir, products_csv_path, capsys, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        cp = tmp_path / "cp.csv"
        cp.write_text("setting,value\nstation_carbs_g.3,80\n"
                      "nudge.2.Salt Capsule,-1\n", encoding="utf-8")
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir),
              "--nutrition", str(products_csv_path),
              "--checkpoint", str(cp),
              "--out", str(run_dir / "legs.html")])
        printed = capsys.readouterr().out
        assert ("By hand    leg 2: 1 fewer Salt Capsule; "
                "leg 3: 80 g credit") in printed
        printed.encode("ascii")

    def test_no_per_leg_row_prints_no_by_hand_line(
        self, run_dir, products_csv_path, capsys, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        cp = tmp_path / "cp.csv"
        cp.write_text("station_carbs_g,40\n", encoding="utf-8")
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir),
              "--nutrition", str(products_csv_path),
              "--checkpoint", str(cp),
              "--out", str(run_dir / "nolegs.html")])
        assert "By hand" not in capsys.readouterr().out

    def test_a_leg_the_course_does_not_have_stops_the_run(
        self, run_dir, products_csv_path, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        cp = tmp_path / "cp.csv"
        cp.write_text("drink_mix_per_leg.12,1\n", encoding="utf-8")
        with pytest.raises(SystemExit, match="leg 12, which does not exist"):
            main(["--gpx", str(run_dir / "course.gpx"),
                  "--start", RACE_START, "--tz", "2",
                  "--results-dir", str(run_dir),
                  "--nutrition", str(products_csv_path),
                  "--checkpoint", str(cp),
                  "--out", str(run_dir / "badleg.html")])


class TestABadFileStopsWithOneLine:
    """A file the runner supplied that the run cannot read ends the run with
    one line naming the file, never a traceback. The runner can fix a file;
    a stack trace only tells them which of our functions was unhappy."""

    @pytest.fixture(autouse=True)
    def _elsewhere(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)

    @staticmethod
    def stop(run_dir, tmp_path, *extra, gpx=None) -> str:
        with pytest.raises(SystemExit) as stopped:
            main(["--gpx", str(gpx or run_dir / "course.gpx"),
                  "--start", RACE_START, "--tz", "2",
                  "--results-dir", str(run_dir),
                  "--out", str(tmp_path / "bad.html"), *extra])
        return str(stopped.value.code)

    def test_a_gpx_that_is_not_xml(self, run_dir, tmp_path):
        bad = tmp_path / "broken.gpx"
        bad.write_text("<gpx><trk><trkseg><trkpt lat=", encoding="utf-8")
        said = self.stop(run_dir, tmp_path, gpx=bad)
        assert "broken.gpx" in said and "GPX" in said

    def test_a_gpx_with_no_track(self, run_dir, tmp_path):
        bad = tmp_path / "empty.gpx"
        bad.write_text('<gpx xmlns="http://www.topografix.com/GPX/1/1"></gpx>',
                       encoding="utf-8")
        assert "empty.gpx" in self.stop(run_dir, tmp_path, gpx=bad)

    def test_a_gear_list_saved_in_a_windows_code_page(self, run_dir, tmp_path):
        bad = tmp_path / "kit.csv"
        bad.write_bytes("item,grams,carried,mandatory\n"
                        "Café mug,100,pack,no\n".encode("cp1252"))
        said = self.stop(run_dir, tmp_path, "--gear", str(bad))
        assert "kit.csv" in said and "UTF-8" in said

    def test_a_stations_table_saved_in_a_windows_code_page(self, run_dir, tmp_path):
        bad = tmp_path / "stops.csv"
        bad.write_bytes("name,km\nRefuge Café,12\n".encode("cp1252"))
        said = self.stop(run_dir, tmp_path, "--stations", str(bad))
        assert "stops.csv" in said and "UTF-8" in said

    def test_a_product_table_it_cannot_read(self, run_dir, tmp_path):
        bad = tmp_path / "shelf.csv"
        bad.write_text("name,unit_g,kcal,carbs_g,sodium_mg,caffeine_mg,category\n"
                       "Gel,-40,90,23,16,0,gel\n", encoding="utf-8")
        assert "shelf.csv" in self.stop(run_dir, tmp_path, "--nutrition", str(bad))

    def test_a_checkpoint_it_cannot_read(self, run_dir, tmp_path):
        bad = tmp_path / "dials.csv"
        bad.write_text("setting,value\nno_such_dial,3\n", encoding="utf-8")
        assert "dials.csv" in self.stop(run_dir, tmp_path, "--checkpoint", str(bad))

    def test_a_results_file_with_no_finish_time_column(self, run_dir, tmp_path):
        """The loader's own complaint is a KeyError that names the columns it
        wanted but not the file, so the file is put in front of it."""
        (tmp_path / "field_2024.csv").write_text("Pos,Runner\n1,A\n",
                                                 encoding="utf-8")
        race = tmp_path / "race.toml"
        race.write_text('[[editions]]\nyear = 2024\nfile = "field_2024.csv"\n'
                        'course_km = 100.0\nfull_course = true\n',
                        encoding="utf-8")
        said = self.stop(run_dir, tmp_path, "--race", str(race))
        assert "field_2024.csv" in said
        assert not said.startswith("'"), "a KeyError's quotes leaked through"


class TestTheSodiumBandIsTheRunnersNumber:
    def test_the_band_defaults_to_the_generic_guidance(self):
        args = parse_args([])
        assert args.sodium_band == [300.0, 800.0]

    def test_a_band_on_the_command_line_reaches_the_plan(self):
        args = parse_args(["--sodium-band", "500", "900"])
        assert args.sodium_band == [500.0, 900.0]

    def test_a_band_the_wrong_way_round_is_an_error(self):
        with pytest.raises(SystemExit):
            parse_args(["--sodium-band", "900", "500"])

    def test_the_penalties_are_not_on_the_command_line(self):
        with pytest.raises(SystemExit):
            parse_args(["--sodium-penalty", "0.1"])
        with pytest.raises(SystemExit):
            parse_args(["--handling-penalty", "0.1"])


class TestWeatherArguments:
    def test_the_lapse_rate_is_unset_for_layering_until_resolved(self):
        args = parse_args([])
        assert args.lapse_rate is None
        assert args.forecast_ele is None

    def test_the_forecast_elevation_is_a_number(self):
        assert parse_args(["--forecast-ele", "2500"]).forecast_ele == 2500.0

    @pytest.mark.parametrize("rate", ["-1", "12"])
    def test_a_lapse_rate_outside_the_physical_band_is_refused(self, rate):
        with pytest.raises(SystemExit):
            parse_args(["--lapse-rate", rate])


class _Stop(Exception):
    """Raised by a spy to end `main` once it has seen what it came for."""


class TestFatigueArgument:
    def test_it_is_left_unset_so_the_engine_default_applies(self):
        assert parse_args([]).fatigue is None

    def test_it_is_a_percentage(self):
        assert parse_args(["--fatigue", "35"]).fatigue == 35.0

    @pytest.mark.parametrize("pct", ["0", "100"])
    def test_both_ends_of_the_range_are_accepted(self, pct):
        assert parse_args(["--fatigue", pct]).fatigue == float(pct)

    @pytest.mark.parametrize("pct", ["-1", "100.5", "nan"])
    def test_a_percentage_outside_zero_to_a_hundred_is_refused(self, pct):
        with pytest.raises(SystemExit):
            parse_args(["--fatigue", pct])

    def test_the_help_reads_its_default_from_the_engine(self, capsys):
        with pytest.raises(SystemExit):
            parse_args(["--help"])
        text = " ".join(capsys.readouterr().out.split())
        assert "Default 27; 0 turns fatigue off" in text

    @pytest.mark.parametrize("given,expected", [
        (["--fatigue", "35"], FatigueCurve(0.35)),
        (["--fatigue", "0"], FatigueCurve(0.0)),
        ([], None),
    ])
    def test_main_gives_the_plan_a_curve_only_when_asked(
        self, monkeypatch, alpine_gpx_path, tmp_path, given, expected
    ):
        monkeypatch.chdir(tmp_path)
        seen = {}

        def spy(route, **kwargs):
            seen.update(kwargs)
            raise _Stop

        monkeypatch.setattr(cli, "build_plan", spy)
        with pytest.raises(_Stop):
            main(["--gpx", str(alpine_gpx_path), "--start", RACE_START, *given])
        assert seen["fatigue"] == expected


class TestWeatherRun:
    def run(self, run_dir, weather_md_path, name, *extra):
        out = run_dir / name
        assert main(["--gpx", str(run_dir / "course.gpx"),
                     "--start", RACE_START, "--tz", "2",
                     "--results-dir", str(run_dir),
                     "--weather", str(weather_md_path), "--out", str(out),
                     *extra]) == 0
        return out

    def test_a_forecast_with_no_rows_is_an_error(self, run_dir, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        empty = tmp_path / "empty.md"
        empty.write_text("**Updated:** 21.9. 11:30 UTC\n", encoding="utf-8")
        with pytest.raises(SystemExit, match="no forecast rows"):
            main(["--gpx", str(run_dir / "course.gpx"),
                  "--start", RACE_START, "--tz", "2",
                  "--results-dir", str(run_dir), "--weather", str(empty),
                  "--out", str(tmp_path / "e.html"), "--quiet"])

    def test_the_summary_names_the_forecast_point(
        self, run_dir, weather_md_path, capsys, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        self.run(run_dir, weather_md_path, "w1.html")
        printed = capsys.readouterr().out
        assert "Alpine Pass 1,900 m at 6.5 C/km, issued 21.9. 11:30" in printed
        assert ("Coldest    -9.7 C feels-like at km 12.7, 2,772 m, Fri 11:00"
                in printed)

    def test_the_forecast_elevation_can_be_overridden(
        self, run_dir, weather_md_path, capsys, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        self.run(run_dir, weather_md_path, "w2.html", "--forecast-ele", "2500")
        assert "Alpine Pass 2,500 m" in capsys.readouterr().out

    def test_the_weather_summary_is_ascii(
        self, run_dir, weather_md_path, capsys, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        self.run(run_dir, weather_md_path, "w3.html")
        printed = capsys.readouterr().out
        assert "Weather " in printed
        printed.encode("ascii")

    def test_the_report_carries_the_weather(
        self, run_dir, weather_md_path, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        content = self.run(run_dir, weather_md_path, "w4.html").read_text(encoding="utf-8")
        assert content.count("<th class=n>Feels</th>") == 1
        assert content.count("id=fig-feels>") == 1


class TestFindCrosscheck:
    def test_named_and_missing_is_an_error(self, tmp_path):
        with pytest.raises(SystemExit, match="no model forecast"):
            find_crosscheck(tmp_path / "nope.json", tmp_path)

    def test_named_and_present_is_returned(self, tmp_path):
        m = tmp_path / "m.json"
        m.write_text("{}", encoding="utf-8")
        assert find_crosscheck(m, tmp_path) == m

    def test_default_found_when_present(self, tmp_path):
        m = tmp_path / DEFAULT_CROSSCHECK
        m.write_text("{}", encoding="utf-8")
        assert find_crosscheck(None, tmp_path) == m

    def test_default_none_when_absent(self, tmp_path):
        assert find_crosscheck(None, tmp_path) is None

    def test_the_argument_is_a_path(self):
        assert parse_args(["--crosscheck", "m.json"]).crosscheck == Path(
            "m.json")
        assert parse_args([]).crosscheck is None


class TestCrossCheckRun:
    def run(self, run_dir, weather_md_path, name, *extra):
        out = run_dir / name
        assert main(["--gpx", str(run_dir / "course.gpx"),
                     "--start", RACE_START, "--tz", "2",
                     "--results-dir", str(run_dir),
                     "--weather", str(weather_md_path), "--out", str(out),
                     *extra]) == 0
        return out

    @pytest.fixture
    def here(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        return tmp_path

    def test_the_summary_says_the_paste_disagrees(
        self, run_dir, weather_md_path, models_json_path, here, capsys
    ):
        self.run(run_dir, weather_md_path, "x1.html",
                 "--crosscheck", str(models_json_path))
        printed = capsys.readouterr().out
        assert ("Check      DISAGREES at 4 of 11 readings; worst Fri 13:00: "
                "paste 1.0 C, models 12.2 to 12.9 C") in printed
        printed.encode("ascii")

    def test_the_summary_names_the_models_and_where_they_are(
        self, run_dir, weather_md_path, models_json_path, here, capsys
    ):
        self.run(run_dir, weather_md_path, "x2.html",
                 "--crosscheck", str(models_json_path))
        assert ("Models     {}: gfs_seamless, icon_seamless, ecmwf_ifs025 "
                "at 46.20, 7.50, 1,900 m".format(models_json_path)
                in capsys.readouterr().out)

    def test_the_default_file_is_read_from_the_working_directory(
        self, run_dir, weather_md_path, models_json_path, here, capsys
    ):
        shutil.copy(models_json_path, here / DEFAULT_CROSSCHECK)
        self.run(run_dir, weather_md_path, "x3.html")
        assert "Check      DISAGREES" in capsys.readouterr().out

    def test_without_models_the_summary_says_what_to_save(
        self, run_dir, weather_md_path, here, capsys
    ):
        from legwork_ultra.crosscheck import models_url

        self.run(run_dir, weather_md_path, "x4.html")
        printed = capsys.readouterr().out
        assert "Check      not held against other models" in printed
        assert models_url(46.2, 7.5, 1900.0, dt.date(2026, 9, 25),
                          dt.date(2026, 9, 26)) in printed

    def test_the_url_asks_for_the_height_the_paste_is_read_at(
        self, run_dir, weather_md_path, here, capsys
    ):
        self.run(run_dir, weather_md_path, "x5.html", "--forecast-ele", "2500")
        assert "&elevation=2500&" in capsys.readouterr().out

    def test_a_refused_request_is_an_error(self, run_dir, weather_md_path, here):
        refused = here / "refused.json"
        refused.write_text('{"error": true, "reason": "Latitude must be in '
                           'range of -90 to 90"}', encoding="utf-8")
        with pytest.raises(SystemExit, match="refused"):
            self.run(run_dir, weather_md_path, "x6.html",
                     "--crosscheck", str(refused))

    def test_models_with_no_forecast_to_check_is_an_error(
        self, run_dir, models_json_path, here
    ):
        with pytest.raises(SystemExit, match="nothing to check"):
            main(["--gpx", str(run_dir / "course.gpx"),
                  "--start", RACE_START, "--tz", "2",
                  "--results-dir", str(run_dir),
                  "--crosscheck", str(models_json_path),
                  "--out", str(run_dir / "x7.html"), "--quiet"])

    def test_the_report_and_the_cards_carry_the_disagreement(
        self, run_dir, weather_md_path, models_json_path, here
    ):
        out = self.run(run_dir, weather_md_path, "x8.html",
                       "--crosscheck", str(models_json_path), "--quiet")
        report_html = out.read_text(encoding="utf-8")
        cards = out.with_name("x8-mobile.html").read_text(encoding="utf-8")
        assert report_html.count("Other models disagree with this forecast") == 1
        assert cards.count("Other models read warmer") >= 1

    def test_the_models_are_read_on_the_plans_clock(
        self, run_dir, weather_md_path, models_json_path, here, capsys
    ):
        """On UTC the paste's readings shift two hours in the models, changing the worst hour."""
        self.run(run_dir, weather_md_path, "x9.html",
                 "--crosscheck", str(models_json_path), "--tz", "0")
        printed = capsys.readouterr().out
        assert "DISAGREES at 3 of 11 readings" in printed
        assert "worst Fri 09:00: paste 0.0 C, models 11.6 to 12.3 C" in printed

    def test_daylight_is_judged_on_the_plans_clock(
        self, run_dir, weather_md_path, models_json_path, here, capsys
    ):
        """On UTC the sun rises earlier, so 07:00 falls in daylight (8.5 C > 7.1 C, < 9.6 C)."""
        d = json.loads(models_json_path.read_text(encoding="utf-8"))
        k = d["hourly"]["time"].index("2026-09-25T09:00")
        for key, series in d["hourly"].items():
            if key.startswith("temperature_2m"):
                series[k] += 1.5
        raised = here / "raised.json"
        raised.write_text(json.dumps(d), encoding="utf-8")
        self.run(run_dir, weather_md_path, "x12.html",
                 "--crosscheck", str(raised), "--tz", "0")
        assert "DISAGREES at 4 of 11 readings" in capsys.readouterr().out

    def test_the_models_are_carried_to_the_height_and_rate_asked_for(
        self, run_dir, weather_md_path, models_json_path, here, capsys
    ):
        """Carried 400 m down from 1,900 m to 1,500 m at 9.8 C/km (+3.9 C)."""
        self.run(run_dir, weather_md_path, "x10.html",
                 "--crosscheck", str(models_json_path),
                 "--forecast-ele", "1500", "--lapse-rate", "9.8")
        assert ("worst Fri 13:00: paste 1.0 C, models 16.1 to 16.8 C"
                in capsys.readouterr().out)

    def test_a_models_file_left_in_the_directory_needs_no_forecast(
        self, run_dir, models_json_path, here, capsys
    ):
        shutil.copy(models_json_path, here / DEFAULT_CROSSCHECK)
        assert main(["--gpx", str(run_dir / "course.gpx"),
                     "--start", RACE_START, "--tz", "2",
                     "--results-dir", str(run_dir),
                     "--out", str(run_dir / "x11.html")]) == 0
        assert "Check " not in capsys.readouterr().out


def _moved(check, change):
    return dataclasses.replace(check, readings=tuple(
        dataclasses.replace(r, **change(r)) for r in check.readings))


def _missed(check, n):
    return _moved(check, lambda r: (
        {"models": 0, "low_c": math.nan, "high_c": math.nan}
        if r in check.readings[-n:] else {}))


class TestCheckLines:
    @pytest.fixture
    def lines(self, alpine_route, alpine_plan, alpine_weather):
        def lines(check, weather=alpine_weather):
            return cli.check_lines(weather, alpine_plan,
                                   float(alpine_route.lat[0]),
                                   float(alpine_route.lon[0]), check,
                                   Path("m.json"))
        return lines

    def test_a_paste_inside_the_models_agrees_at_every_reading(
            self, lines, alpine_check):
        inside = _moved(alpine_check, lambda r: {"paste_c": r.low_c})
        assert lines(inside)[-1] == "Check      agrees at all 11 readings"

    def test_readings_the_models_miss_are_counted_not_passed(
            self, lines, alpine_check):
        inside = _moved(alpine_check, lambda r: {"paste_c": r.low_c})
        assert lines(_missed(inside, 2))[-1] == (
            "Check      agrees at 9 readings; the models do not reach the "
            "other 2")

    def test_a_disagreement_counts_only_the_readings_checked(
            self, lines, alpine_check):
        assert lines(_missed(alpine_check, 2))[-1] == (
            "Check      DISAGREES at 4 of 9 readings; worst Fri 13:00: paste "
            "1.0 C, models 12.2 to 12.9 C; the models do not reach the "
            "other 2")

    def test_models_that_miss_the_race_check_nothing(self, lines,
                                                     alpine_check):
        assert lines(_missed(alpine_check, 11))[-1] == (
            "Check      nothing checked; the models do not reach the plan")

    def test_a_paste_that_misses_the_race_has_nothing_to_check(
            self, lines, alpine_check):
        assert lines(dataclasses.replace(alpine_check, readings=()))[-1] == (
            "Check      nothing to check; the forecast does not reach the "
            "plan")

    def test_without_models_a_paste_that_misses_the_race_asks_for_none(
            self, lines, alpine_plan, alpine_forecast):
        gone = dataclasses.replace(alpine_forecast, rows=alpine_forecast.rows[-2:])
        weather = course_weather(alpine_plan, gone, STANDARD_LAPSE_C_PER_KM)
        assert lines(None, weather) == [
            "Check      nothing to check; the forecast does not reach the "
            "plan"]

    def test_a_models_file_with_no_point_prints_only_its_models(
            self, lines, alpine_check):
        bare = dataclasses.replace(alpine_check.models, lat=None, lon=None,
                                   ele_m=None)
        assert lines(dataclasses.replace(alpine_check, models=bare))[0] == (
            "Models     m.json: gfs_seamless, icon_seamless, ecmwf_ifs025")


class TestMobileCLI:
    def test_cli_exports_mobile_companion_by_default(self, tmp_path, course_gpx, monkeypatch):
        monkeypatch.chdir(tmp_path)
        out_html = tmp_path / "race-pacing.html"
        mobile_html = tmp_path / "race-pacing-mobile.html"
        main([
            "--gpx", str(course_gpx),
            "--hours", "22",
            "--start", RACE_START,
            "--tz", "2",
            "--out", str(out_html),
        ])
        assert out_html.exists()
        assert mobile_html.exists()
        assert len(mobile_html.read_bytes()) < 100_000
        assert "Dark from" in mobile_html.read_text(encoding="utf-8")

    def test_cli_respects_no_mobile_flag(self, tmp_path, course_gpx, monkeypatch):
        monkeypatch.chdir(tmp_path)
        out_html = tmp_path / "race-pacing.html"
        mobile_html = tmp_path / "race-pacing-mobile.html"
        main([
            "--gpx", str(course_gpx),
            "--hours", "22",
            "--start", RACE_START,
            "--out", str(out_html),
            "--no-mobile",
        ])
        assert out_html.exists()
        assert not mobile_html.exists()

    def test_cli_custom_mobile_path(self, tmp_path, course_gpx, monkeypatch):
        monkeypatch.chdir(tmp_path)
        out_html = tmp_path / "race-pacing.html"
        custom_mobile = tmp_path / "custom-deck.html"
        main([
            "--gpx", str(course_gpx),
            "--hours", "22",
            "--start", RACE_START,
            "--out", str(out_html),
            "--mobile", str(custom_mobile),
        ])
        assert out_html.exists()
        assert custom_mobile.exists()

    def test_cli_bare_mobile_flag(self, tmp_path, course_gpx, monkeypatch):
        monkeypatch.chdir(tmp_path)
        out_html = tmp_path / "bare.html"
        mobile_html = tmp_path / "bare-mobile.html"
        main([
            "--gpx", str(course_gpx),
            "--hours", "22",
            "--start", RACE_START,
            "--out", str(out_html),
            "--mobile",
        ])
        assert out_html.exists()
        assert mobile_html.exists()

    def test_cli_prints_mobile_summary_when_not_quiet(
        self, run_dir, capsys, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        out = run_dir / "sum.html"
        main(["--gpx", str(run_dir / "course.gpx"),
              "--start", RACE_START, "--tz", "2",
              "--results-dir", str(run_dir), "--out", str(out)])
        printed = capsys.readouterr().out
        assert "Mobile cue cards:" in printed
        assert "sum-mobile.html" in printed


class TestTheSampleRace:
    def test_it_builds_as_shipped(self, tmp_path, monkeypatch, capsys):
        """The README sends people to examples/sample-race to run `legwork`
        there. It first shipped without a course, so that run failed; copied
        as it is, the folder has to build every output, forecast included."""
        sample = tmp_path / "sample-race"
        shutil.copytree(PROJECT_ROOT / "examples" / "sample-race", sample)
        monkeypatch.chdir(sample)
        assert main([]) == 0
        for name in ("sample-race-plan.html", "sample-race-plan-mobile.html",
                     "sample-race-plan-packing.csv"):
            assert (sample / name).exists(), name
        printed = capsys.readouterr().out
        assert "Sample Pass 1,900 m" in printed
        assert "Stations   7 waypoints" in printed
