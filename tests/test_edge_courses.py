"""Regression tests covering diverse ultra courses and file dialects."""
from __future__ import annotations

import datetime as dt
import json
import re
import time

import pytest

from legwork_ultra.aidstations import Leg
from legwork_ultra.cli import main
from legwork_ultra.grid import solve_grid
from legwork_ultra.nutrition import FuelTargets, load_products
from legwork_ultra.route import Route
from legwork_ultra.weather import load_open_meteo_forecast
from tests.synth import (
    make_arctic_course,
    make_flat_course,
    make_out_and_back_course,
    make_southern_hemi_course,
    make_sparse_course,
    make_us_western_course,
    write_gpx,
)


class TestDiverseCoursesEndToEnd:
    def test_flat_course_without_sustained_climbs_builds_cleanly(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        gpx = make_flat_course(tmp_path / "flat.gpx")
        out = tmp_path / "flat.html"
        assert main(["--gpx", str(gpx), "--hours", "12", "--start", "2026-06-06T06:00",
                     "--tz", "1", "--out", str(out), "--quiet"]) == 0
        html = out.read_text(encoding="utf-8")
        assert "No sustained climbs or descents of 150 m or more" in html

    def test_out_and_back_with_stations_csv_keeps_all_passes(
        self, tmp_path, products_csv_path, monkeypatch, capsys
    ):
        monkeypatch.chdir(tmp_path)
        gpx = make_out_and_back_course(tmp_path / "oob.gpx")
        st = tmp_path / "stations.csv"
        st.write_text(
            "name,km,capabilities,cutoff\nMid Out,15,Food,\nTurn,40,Food,16:00\nMid Back,65,Food,\n",
            encoding="utf-8",
        )
        out = tmp_path / "oob.html"
        assert main(["--gpx", str(gpx), "--stations", str(st),
                     "--nutrition", str(products_csv_path),
                     "--hours", "16", "--start", "2026-06-27T05:00",
                     "--tz", "-7", "--out", str(out)]) == 0
        assert "4 food legs" in capsys.readouterr().out
        html = out.read_text(encoding="utf-8")
        assert "Mid Out" in html and "Turn" in html and "Mid Back" in html
        assert "120.200&deg;W" in html

    def test_western_and_southern_hemisphere_coordinates_format_correctly(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        us_gpx = make_us_western_course(tmp_path / "us.gpx")
        us_out = tmp_path / "us.html"
        assert main(["--gpx", str(us_gpx), "--hours", "28", "--start", "2026-06-27T05:00",
                     "--tz", "-7", "--out", str(us_out), "--quiet"]) == 0
        us_footer = re.search(r"<footer>.*?</footer>", us_out.read_text(encoding="utf-8"), re.S).group(0)
        assert "39.200&deg;N, 120.240&deg;W" in us_footer
        assert "-120." not in us_footer

        nz_gpx = make_southern_hemi_course(tmp_path / "nz.gpx")
        nz_out = tmp_path / "nz.html"
        assert main(["--gpx", str(nz_gpx), "--hours", "14", "--start", "2026-02-14T06:00",
                     "--tz", "13", "--out", str(nz_out), "--quiet"]) == 0
        nz_footer = re.search(r"<footer>.*?</footer>", nz_out.read_text(encoding="utf-8"), re.S).group(0)
        assert "38.150&deg;S, 176.250&deg;E" in nz_footer
        assert "-38." not in nz_footer

    def test_sparse_gpx_does_not_oversmooth_ascent(self, tmp_path):
        gpx = make_sparse_course(tmp_path / "sparse.gpx")
        r = Route.from_gpx(gpx)
        assert r.total_ascent == pytest.approx(r.total_ascent_raw, rel=0.01)

    def test_arctic_midnight_sun_summary_and_report_succeed(
        self, tmp_path, monkeypatch, capsys
    ):
        monkeypatch.chdir(tmp_path)
        gpx = make_arctic_course(tmp_path / "arctic.gpx")
        out = tmp_path / "arctic.html"
        assert main(["--gpx", str(gpx), "--hours", "14", "--start", "2026-06-21T08:00",
                     "--tz", "2", "--out", str(out)]) == 0
        printed = capsys.readouterr().out
        assert "polar day/night" in printed
        assert out.exists()

    def test_single_leg_twelve_hour_grid_solves_quickly(self, products_csv_path):
        products = load_products(products_csv_path)
        leg = Leg(
            index=1, start_station=None, end_station=None,
            start_i=0, end_i=100, start_km=0.0, end_km=60.0,
            ascent=1500.0, descent=1500.0,
            start_seconds=0.0, end_seconds=12.0 * 3600.0,
            start_clock=dt.datetime(2026, 6, 1, 6, 0),
            end_clock=dt.datetime(2026, 6, 1, 18, 0),
        )
        t0 = time.perf_counter()
        grid = solve_grid([leg], products, FuelTargets())
        assert time.perf_counter() - t0 < 2.0
        assert len(grid[0].counts) == 10


class TestGpxDialectsAndOpenMeteoPrimary:
    @pytest.mark.parametrize("ns", [
        "http://www.topografix.com/GPX/1/1",
        "http://www.topografix.com/GPX/1/0",
        None,
    ])
    def test_parses_gpx_11_10_and_namespaceless(self, tmp_path, ns):
        pts = [(46.0 + i * 0.001, 7.0, 1000.0 + i * 10.0) for i in range(10)]
        wpts = [(pts[5][0], pts[5][1], "Stop", "Food", "AID")]
        p = write_gpx(tmp_path / "d.gpx", pts, wpts, name="Dialect Test", ns=ns)
        r = Route.from_gpx(p)
        assert r.name == "Dialect Test"
        assert len(r) == 10

    def test_open_meteo_json_works_as_primary_weather_input(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        gpx = make_flat_course(tmp_path / "flat.gpx")
        om = tmp_path / "forecast.json"
        times = [
            (dt.datetime(2026, 6, 6, 5) + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M")
            for h in range(16)
        ]
        om.write_text(
            json.dumps({
                "latitude": 51.5,
                "longitude": -0.1,
                "elevation": 50.0,
                "utc_offset_seconds": 3600,
                "hourly_units": {
                    "time": "iso8601",
                    "temperature_2m": "°C",
                    "wind_speed_10m": "km/h",
                    "wind_gusts_10m": "km/h",
                },
                "hourly": {
                    "time": times,
                    "temperature_2m": [8.0 + 0.5 * h for h in range(16)],
                    "wind_speed_10m": [15.0] * 16,
                    "wind_gusts_10m": [25.0] * 16,
                    "wind_direction_10m": [225] * 16,
                    "freezing_level_height": [2400.0] * 16,
                    "cloud_cover_high": [20] * 16,
                    "cloud_cover_mid": [10] * 16,
                    "cloud_cover_low": [0] * 16,
                },
            }),
            encoding="utf-8",
        )
        fc = load_open_meteo_forecast(om, tz_hours=1.0)
        assert len(fc) == 16
        assert fc.rows[0].heading == "SW"
        out = tmp_path / "om.html"
        assert main(["--gpx", str(gpx), "--hours", "12", "--start", "2026-06-06T06:00",
                     "--tz", "1", "--weather", str(om), "--out", str(out), "--quiet"]) == 0
        assert "id=fig-feels>" in out.read_text(encoding="utf-8")
