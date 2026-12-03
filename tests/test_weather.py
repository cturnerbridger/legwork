"""Parsing a Windguru export and reading it at any moment."""
from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import pytest

from legwork_ultra.weather import Forecast, interpolate, load_forecast

HEADER = (
    "| Date | Time | Wind speed (knots) | Wind gusts (knots) "
    "| Arrow Direction (Heading) | Wind Origin (Blowing from) "
    "| Temperature (°C) | 0° isotherm (m) "
    "| Cloud cover (%) High / Mid / Low |\n"
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
)


def _write(tmp_path: Path, body: str, preamble: str = "") -> Path:
    p = tmp_path / "forecast.md"
    p.write_text(preamble + HEADER + body, encoding="utf-8")
    return p


class TestLoadForecast:
    def test_the_fixture_has_every_reading(self, alpine_forecast):
        assert len(alpine_forecast) == 15
        assert alpine_forecast.rows[0].time == dt.datetime(2026, 9, 25, 7)
        assert alpine_forecast.rows[-1].time == dt.datetime(2026, 9, 26, 15)

    def test_the_header_lines_are_read(self, alpine_forecast):
        assert alpine_forecast.name == "Alpine Pass"
        assert alpine_forecast.lat == pytest.approx(46.2)
        assert alpine_forecast.lon == pytest.approx(7.5)
        assert alpine_forecast.ele_m == pytest.approx(1900.0)
        assert alpine_forecast.updated == "21.9. 11:30 UTC"
        assert alpine_forecast.source_url == "https://www.windguru.cz/000000"

    def test_a_reading_carries_every_column(self, alpine_forecast):
        first = alpine_forecast.rows[0]
        assert first.wind_speed_kt == 2.0
        assert first.wind_gust_kt == 7.0
        assert first.heading == "W"
        assert first.origin == "E"
        assert first.temp_c == 3.0
        assert first.freezing_m == 2500.0
        assert first.cloud_pct == (9, None, None)
        assert first.wind_str == "2 (7) kt W"

    def test_a_file_without_header_lines_still_loads(self, tmp_path):
        p = _write(tmp_path, "| **Fr 25.** | 07h | 2 | 7 | **W** | E | 3 "
                             "| 2.5k | 9 / – / – |\n")
        f = load_forecast(p, 2026, 9)
        assert len(f) == 1
        assert (f.name, f.lat, f.lon, f.ele_m, f.updated, f.source_url) == (
            None, None, None, None, None, None)

    def test_a_location_without_an_elevation_leaves_it_unknown(self, tmp_path):
        p = _write(tmp_path,
                   "| **Fr 25.** | 07h | 2 | 7 | **W** | E | 3 | 2.5k "
                   "| – / – / – |\n",
                   preamble="**Location:** Somewhere, 45.0, 7.0\n\n")
        f = load_forecast(p, 2026, 9)
        assert (f.name, f.lat, f.lon, f.ele_m) == ("Somewhere", 45.0, 7.0, None)

    def test_a_source_that_is_not_a_web_address_is_dropped(self, tmp_path):
        """It becomes an href in the report, so only http(s) gets through."""
        p = _write(tmp_path,
                   "| **Fr 25.** | 07h | 2 | 7 | **W** | E | 3 | 2.5k "
                   "| – / – / – |\n",
                   preamble="**Source:** javascript:alert(1)\n\n")
        assert load_forecast(p, 2026, 9).source_url is None

    @pytest.mark.parametrize("cell,expected", [
        ("2.5k", 2500.0), ("3k", 3000.0), ("1800", 1800.0), ("–", None),
    ])
    def test_the_freezing_level_is_read_as_metres(self, tmp_path, cell,
                                                  expected):
        p = _write(tmp_path, "| **Fr 25.** | 07h | 2 | 7 | **W** | E | 3 "
                             "| {} | – / – / – |\n".format(cell))
        assert load_forecast(p, 2026, 9).rows[0].freezing_m == expected

    def test_the_cloud_column_is_three_layers(self, tmp_path):
        p = _write(tmp_path, "| **Fr 25.** | 07h | 2 | 7 | **W** | E | 3 "
                             "| 2.5k | – / 38 / 10 |\n")
        assert load_forecast(p, 2026, 9).rows[0].cloud_pct == (None, 38, 10)

    def test_the_month_rolls_forward_when_the_day_falls(self, tmp_path):
        """A race on the 30th must not have its second day put a month early."""
        p = _write(tmp_path,
                   "| **We 30.** | 21h | 2 | 7 | **W** | E | 3 | 2.5k "
                   "| – / – / – |\n"
                   "| **Th 1.** | 03h | 2 | 7 | **W** | E | 3 | 2.5k "
                   "| – / – / – |\n")
        rows = load_forecast(p, 2026, 9).rows
        assert rows[0].time == dt.datetime(2026, 9, 30, 21)
        assert rows[1].time == dt.datetime(2026, 10, 1, 3)

    def test_the_year_rolls_forward_after_december(self, tmp_path):
        p = _write(tmp_path,
                   "| **Th 31.** | 21h | 2 | 7 | **W** | E | 3 | 2.5k "
                   "| – / – / – |\n"
                   "| **Fr 1.** | 03h | 2 | 7 | **W** | E | 3 | 2.5k "
                   "| – / – / – |\n")
        assert load_forecast(p, 2026, 12).rows[1].time == dt.datetime(
            2027, 1, 1, 3)

    def test_a_table_with_no_readings_is_an_error(self, tmp_path):
        """A broken table is not a forecast of no weather."""
        p = _write(tmp_path, "")
        with pytest.raises(ValueError, match="no forecast rows"):
            load_forecast(p, 2026, 9)


def _forecast(*readings: tuple[int, int, float, float, str]) -> Forecast:
    """A forecast from (day, hour, temp, wind_kt, heading) tuples."""
    from legwork_ultra.weather import WeatherForecast

    return Forecast(rows=tuple(
        WeatherForecast(
            time=dt.datetime(2026, 9, day, hour), wind_speed_kt=wind,
            wind_gust_kt=wind * 2, heading=heading, origin="-", temp_c=temp,
            freezing_m=None, cloud_pct=(None, None, None))
        for day, hour, temp, wind, heading in readings))


class TestInterpolate:
    START = dt.datetime(2026, 9, 25, 7)

    def test_numbers_are_linear_between_readings(self, alpine_forecast):
        """08h lies halfway between 07h at 3 C and 09h at 0 C."""
        at = interpolate(alpine_forecast, self.START, [3600.0])
        assert float(at.temp_c[0]) == pytest.approx(1.5)

    def test_the_night_gap_is_bridged_not_jumped(self, alpine_forecast):
        """21h reads 6 C and 03h reads 5 C: midnight is 5.5, not either end.

        The old nearest-reading rule flipped from one to the other at 00:00.
        """
        at = interpolate(alpine_forecast, self.START, [17 * 3600.0])
        assert float(at.temp_c[0]) == pytest.approx(5.5)
        assert at.heading[0] == "SSE"

    def test_nothing_before_the_first_reading(self, alpine_forecast):
        at = interpolate(alpine_forecast, self.START, [-1.0])
        assert math.isnan(float(at.temp_c[0]))
        assert at.heading[0] is None
        assert at.cloud_pct[0] is None

    def test_nothing_after_the_last_reading(self, alpine_forecast):
        """A forecast is never stretched past its ends."""
        at = interpolate(alpine_forecast, self.START, [1e9])
        assert math.isnan(float(at.wind_kt[0]))
        assert at.heading[0] is None

    def test_categories_take_the_nearest_reading(self):
        f = _forecast((25, 7, 0.0, 2.0, "N"), (25, 9, 0.0, 2.0, "S"))
        start = dt.datetime(2026, 9, 25, 7)
        at = interpolate(f, start, [1800.0, 5400.0])
        assert at.heading == ("N", "S")

    def test_a_tie_goes_to_the_earlier_reading(self):
        f = _forecast((25, 7, 0.0, 2.0, "N"), (25, 9, 0.0, 2.0, "S"))
        at = interpolate(f, dt.datetime(2026, 9, 25, 7), [3600.0])
        assert at.heading == ("N",)

    def test_a_missing_freezing_level_is_nan(self):
        f = _forecast((25, 7, 0.0, 2.0, "N"), (25, 9, 0.0, 2.0, "S"))
        at = interpolate(f, dt.datetime(2026, 9, 25, 7), [0.0])
        assert math.isnan(float(at.freezing_m[0]))

    def test_the_readings_are_exact_at_their_own_times(self, alpine_forecast):
        seconds = [(r.time - self.START).total_seconds()
                   for r in alpine_forecast.rows]
        at = interpolate(alpine_forecast, self.START, seconds)
        assert at.temp_c.tolist() == [r.temp_c for r in alpine_forecast.rows]
        assert list(at.heading) == [r.heading for r in alpine_forecast.rows]
