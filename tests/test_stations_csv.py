"""Tests for `stations.csv` loading and out-and-back station placement."""
from __future__ import annotations

import datetime as dt

import pytest

from legwork_ultra.aidstations import CREW, FOOD, GATE, TIMING, derive_legs, load_stations_csv
from legwork_ultra.pacing import build_plan
from legwork_ultra.route import Route
from tests.synth import make_out_and_back_course


class TestLoadStationsCsv:
    def test_km_placement_preserves_both_passes_of_an_out_and_back(self, tmp_path):
        route = Route.from_gpx(make_out_and_back_course(tmp_path / "oob.gpx"))
        plan = build_plan(route, 16.0, dt.datetime(2026, 6, 27, 5, 0))
        csv_path = tmp_path / "stations.csv"
        csv_path.write_text(
            "\n".join([
                "name,km,capabilities,cutoff",
                "Mid Out,15.0,,",
                "Turnaround,40.0,\"Food, Crew\",Sat 16:00",
                "Mid Back,65.0,Food,20:30",
                "Waterless Check,72.0,Timing,",
            ]) + "\n",
            encoding="utf-8",
        )
        stations = load_stations_csv(csv_path, route, plan)
        assert [s.name for s in stations] == [
            "Mid Out", "Turnaround", "Mid Back", "Waterless Check"
        ]
        assert [round(s.km, 1) for s in stations] == [15.0, 40.0, 65.0, 72.0]
        # Blank capabilities defaults to Food.
        assert FOOD in stations[0].capabilities
        assert CREW in stations[1].capabilities
        assert GATE in stations[1].capabilities
        assert stations[1].gate == dt.datetime(2026, 6, 27, 16, 0)
        assert stations[2].gate == dt.datetime(2026, 6, 27, 20, 30)
        assert stations[3].capabilities == frozenset({TIMING})

        food_legs = derive_legs(route, stations, FOOD, plan=plan)
        assert len(food_legs) == 4
        assert [round(l.start_km, 1) for l in food_legs] == [0.0, 15.0, 40.0, 65.0]

    def test_lat_lon_fallback_when_km_is_blank(self, tmp_path):
        route = Route.from_gpx(make_out_and_back_course(tmp_path / "oob.gpx"))
        csv_path = tmp_path / "stations.csv"
        csv_path.write_text(
            f"name,km,lat,lon,capabilities\nTurnaround,,{route.lat[400]:.6f},{route.lon[400]:.6f},Food\n",
            encoding="utf-8",
        )
        stations = load_stations_csv(csv_path, route)
        assert len(stations) == 1
        assert stations[0].km == pytest.approx(40.0, abs=0.2)

    def test_missing_location_raises_clear_error(self, tmp_path):
        route = Route.from_gpx(make_out_and_back_course(tmp_path / "oob.gpx"))
        csv_path = tmp_path / "stations.csv"
        csv_path.write_text("name,km,lat,lon\nLost,,,\n", encoding="utf-8")
        with pytest.raises(ValueError, match="needs either 'km' or 'lat'"):
            load_stations_csv(csv_path, route)

    def test_missing_name_column_raises(self, tmp_path):
        route = Route.from_gpx(make_out_and_back_course(tmp_path / "oob.gpx"))
        csv_path = tmp_path / "stations.csv"
        csv_path.write_text("station,km\nA,10\n", encoding="utf-8")
        with pytest.raises(ValueError, match="missing required 'name'"):
            load_stations_csv(csv_path, route)
