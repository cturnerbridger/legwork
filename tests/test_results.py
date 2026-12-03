"""Tests for loading historical race results."""
from __future__ import annotations

import pytest

from legwork_ultra.results import (
    Edition,
    comparable_fields,
    load_all_fields,
    load_field,
)


def _edition(year: int = 2024, **kw) -> Edition:
    return Edition(
        year=year,
        filename=f"results_{year}.csv",
        course_km=96.0,
        full_course=True,
        note="Full course.",
        **kw,
    )


class TestTimeParsing:
    def test_parses_hours_minutes_seconds(self, tmp_path):
        csv = tmp_path / "r.csv"
        csv.write_text("Pl,Pet,Name,Tempo,Anno\n1,1,A,01:02:03,1990\n", encoding="utf-8")
        field = load_field(csv, _edition())
        assert field.finishers["seconds"].iloc[0] == pytest.approx(3723)

    def test_parses_hours_minutes(self, tmp_path):
        csv = tmp_path / "r.csv"
        csv.write_text("Rank,Runner,Finish Time\n1,A,22:15\n", encoding="utf-8")
        field = load_field(csv, _edition())
        assert field.finishers["hours"].iloc[0] == pytest.approx(22.25)

    def test_parses_numeric_hours_column(self, tmp_path):
        csv = tmp_path / "r.csv"
        csv.write_text("hours\n18.5\n22.0\n", encoding="utf-8")
        field = load_field(csv, _edition())
        assert list(field.finishers["hours"]) == [18.5, 22.0]
        assert list(field.finishers["place"]) == [1.0, 2.0]

    def test_handles_times_beyond_twenty_four_hours(self, tmp_path):
        csv = tmp_path / "r.csv"
        csv.write_text("Place,Bib,Name,Time,YOB\n1,1,A,29:29:26,1988\n", encoding="utf-8")
        field = load_field(csv, _edition())
        assert field.finishers["hours"].iloc[0] == pytest.approx(29.4906, abs=1e-3)

    def test_hours_is_seconds_over_thirty_six_hundred(self, alpine_fields):
        for field in alpine_fields.values():
            f = field.finishers
            assert f["hours"].equals(f["seconds"] / 3600.0)

    def test_unparseable_rows_are_dropped_not_zeroed(self, tmp_path):
        csv = tmp_path / "r.csv"
        csv.write_text(
            "Pl,Pet,Name,Tempo,Anno\n1,1,A,01:02:03,1990\n2,2,B,DNF,1990\n",
            encoding="utf-8",
        )
        assert len(load_field(csv, _edition())) == 1


class TestSchemaFlexibility:
    def test_reads_both_synthetic_editions_into_same_columns(self, alpine_fields):
        assert list(alpine_fields[2024].finishers.columns) == list(
            alpine_fields[2025].finishers.columns
        )
        assert set(alpine_fields[2024].finishers.columns) >= {
            "place", "bib", "name", "birth_year", "seconds", "hours"
        }

    def test_explicit_column_mapping_works(self, tmp_path):
        csv = tmp_path / "r.csv"
        csv.write_text("Posizione,Codice,Atleta,Durata\n1,77,Alice,14:30:00\n", encoding="utf-8")
        ed = _edition(columns={
            "place": "Posizione",
            "bib": "Codice",
            "name": "Atleta",
            "time": "Durata",
        })
        field = load_field(csv, ed)
        assert field.finishers["name"].iloc[0] == "Alice"
        assert field.finishers["bib"].iloc[0] == 77
        assert field.finishers["hours"].iloc[0] == pytest.approx(14.5)

    def test_a_missing_time_column_raises(self, tmp_path):
        csv = tmp_path / "r.csv"
        csv.write_text("Rank,Bib,Name\n1,1,A\n", encoding="utf-8")
        with pytest.raises(KeyError):
            load_field(csv, _edition())

    def test_a_missing_mapped_column_raises(self, tmp_path):
        csv = tmp_path / "r.csv"
        csv.write_text("Time\n14:00:00\n", encoding="utf-8")
        with pytest.raises(KeyError):
            load_field(csv, _edition(columns={"time": "Clock"}))


class TestEditionMetadata:
    def test_only_comparable_editions_are_returned(self, alpine_fields):
        assert sorted(comparable_fields(alpine_fields)) == [2024]

    def test_the_field_exposes_its_editions_year(self, alpine_fields):
        for year, field in alpine_fields.items():
            assert field.year == year

    def test_load_all_fields_without_editions_returns_empty(self, tmp_path):
        assert load_all_fields(tmp_path) == {}

    def test_missing_files_are_skipped_rather_than_raising(self, tmp_path):
        assert load_all_fields(tmp_path, editions=[_edition(2024)]) == {}


class TestFieldStatistics:
    def test_placing_first_beats_everyone(self, alpine_fields):
        field = alpine_fields[2024]
        assert field.placing_for(field.winning_hours - 0.01) == 1

    def test_placing_last_beats_nobody(self, alpine_fields):
        field = alpine_fields[2024]
        assert field.placing_for(field.slowest_hours + 0.01) == len(field) + 1

    def test_the_median_time_sits_near_the_middle(self, alpine_fields):
        field = alpine_fields[2024]
        assert 45.0 < field.percentile_for(field.median_hours) < 55.0

    def test_percentile_falls_as_the_target_slows(self, alpine_fields):
        field = alpine_fields[2024]
        assert field.percentile_for(18.0) > field.percentile_for(24.0)

    def test_placing_rises_as_the_target_slows(self, alpine_fields):
        field = alpine_fields[2024]
        assert field.placing_for(18.0) < field.placing_for(24.0)

    def test_winner_is_faster_than_median(self, alpine_fields):
        for field in alpine_fields.values():
            assert field.winning_hours < field.median_hours < field.slowest_hours

    def test_short_course_produces_faster_times_than_full_course(self, alpine_fields):
        assert alpine_fields[2024].median_hours - alpine_fields[2025].median_hours > 4.0
        assert 40.0 < alpine_fields[2024].percentile_for(22.0) < 60.0
        assert alpine_fields[2025].percentile_for(22.0) < 25.0
