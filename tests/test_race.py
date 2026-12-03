"""Tests for `race.toml` configuration loading and CLI layering."""
from __future__ import annotations

import pytest

from legwork_ultra.cli import main
from legwork_ultra.race import load_race_config
from tests.synth import make_flat_course, make_results_fixtures


class TestLoadRaceConfig:
    def test_loads_all_fields_and_resolves_relative_paths(self, tmp_path):
        sub = tmp_path / "races" / "my-ultra"
        sub.mkdir(parents=True)
        cfg_file = sub / "race.toml"
        cfg_file.write_text(
            """\
name = "My Ultra 100"
gpx = "course.gpx"
start = "2026-06-27T05:00"
hours = 24.5
tz = -7.0
fatigue = 20.0
out = "out/plan.html"
advertised_km = 100.0
advertised_ascent_m = 4500.0
stations = "stations.csv"
nutrition = "nutrition.csv"
gear = "gear.csv"
weather = "forecast.json"
crosscheck = "models.json"
forecast_ele = 1500.0
lapse_rate = 6.0

[[editions]]
year = 2024
file = "results/2024.csv"
course_km = 100.0
full_course = true
note = "Full course."
columns = { time = "Finish", place = "Pos" }
""",
            encoding="utf-8",
        )
        cfg = load_race_config(cfg_file)
        assert cfg.name == "My Ultra 100"
        assert cfg.gpx == sub / "course.gpx"
        assert cfg.start == "2026-06-27T05:00"
        assert cfg.hours == 24.5
        assert cfg.tz == -7.0
        assert cfg.fatigue == 20.0
        assert cfg.out == sub / "out" / "plan.html"
        assert cfg.advertised_km == 100.0
        assert cfg.advertised_ascent_m == 4500.0
        assert cfg.stations == sub / "stations.csv"
        assert len(cfg.editions) == 1
        assert cfg.editions[0].year == 2024
        assert cfg.editions[0].filename == str(sub / "results" / "2024.csv")
        assert cfg.editions[0].columns == {"time": "Finish", "place": "Pos"}

    def test_unknown_top_level_key_raises(self, tmp_path):
        p = tmp_path / "race.toml"
        p.write_text('name = "X"\nbanana = 1\n', encoding="utf-8")
        with pytest.raises(ValueError, match="unknown key.*banana"):
            load_race_config(p)

    def test_unknown_edition_key_raises(self, tmp_path):
        p = tmp_path / "race.toml"
        p.write_text('[[editions]]\nyear = 2024\nfile = "a.csv"\nextra = 1\n', encoding="utf-8")
        with pytest.raises(ValueError, match="unknown key.*extra"):
            load_race_config(p)

    def test_invalid_toml_raises_value_error(self, tmp_path):
        p = tmp_path / "race.toml"
        p.write_text("name = [unclosed\n", encoding="utf-8")
        with pytest.raises(ValueError, match="invalid TOML"):
            load_race_config(p)


class TestRaceLayering:
    def test_auto_discovers_race_toml_and_cli_flags_win(
        self, tmp_path, monkeypatch, capsys
    ):
        make_flat_course(tmp_path / "course.gpx")
        make_results_fixtures(tmp_path)
        (tmp_path / "race.toml").write_text(
            """\
name = "Sierra Test 100"
gpx = "course.gpx"
start = "2026-07-04T06:00"
hours = 14.0
tz = -7.0
out = "from-toml.html"
advertised_km = 100.0

[[editions]]
year = 2024
file = "results_2024.csv"
course_km = 100.0
full_course = true
note = "Full course."
""",
            encoding="utf-8",
        )
        monkeypatch.chdir(tmp_path)

        # Zero flags: race.toml drives everything.
        assert main([]) == 0
        out = tmp_path / "from-toml.html"
        assert out.exists()
        html = out.read_text(encoding="utf-8")
        assert "Sierra Test 100 &mdash; a 14-hour plan" in html
        assert "The organisers advertise 100 km." in html
        assert "fig-field-2024" in html
        assert "2025 was not" not in html

        # Explicit CLI flags override race.toml.
        override_out = tmp_path / "cli-override.html"
        assert main(["--hours", "16", "--title", "CLI Title", "--out", str(override_out), "--quiet"]) == 0
        html2 = override_out.read_text(encoding="utf-8")
        assert "CLI Title &mdash; a 16-hour plan" in html2
        assert "Where 16 hours would have placed you, 2024" in html2

    def test_missing_explicit_race_toml_errors(self, tmp_path):
        with pytest.raises(SystemExit, match="no race config"):
            main(["--race", str(tmp_path / "missing.toml")])
