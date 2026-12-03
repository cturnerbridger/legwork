"""Holding a pasted forecast against independent models."""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
from pathlib import Path

import pytest

from legwork_ultra.crosscheck import (DARK_TOLERANCE_C, DAY_TOLERANCE_C,
                                 cross_check, load_models, models_url,
                                 models_url_for, which_way)
from legwork_ultra.weather import Forecast, WeatherForecast

#: Synthetic high alpine pass where the fixtures sit; in late September noon
#: is light and 02:00 is dark.
LAT, LON, TZ = 46.2578, 10.5812, 2.0


def _models_file(tmp_path: Path, hourly: dict, offset_s: int = 7200,
                 ele: float = 1881.0, units: dict | None = None) -> Path:
    """An Open-Meteo response with just the fields the loader reads."""
    if units is None:
        units = {k: "°C" for k in hourly if k != "time"}
    p = tmp_path / "models.json"
    p.write_text(json.dumps({
        "latitude": LAT, "longitude": LON, "elevation": ele,
        "utc_offset_seconds": offset_s,
        "hourly_units": {"time": "iso8601", **units},
        "hourly": hourly,
    }), encoding="utf-8")
    return p


def _three(tmp_path: Path, hour: str, a, b, c, ele: float = 1881.0) -> Path:
    """Three models reading `a`, `b` and `c` at one hour on 25 September."""
    return _models_file(tmp_path, {
        "time": ["2026-09-25T" + hour],
        "temperature_2m_gfs_seamless": [a],
        "temperature_2m_icon_seamless": [b],
        "temperature_2m_ecmwf_ifs025": [c],
    }, ele=ele)


def _row(when: dt.datetime, temp: float) -> WeatherForecast:
    return WeatherForecast(time=when, wind_speed_kt=2.0, wind_gust_kt=4.0,
                           heading="N", origin="S", temp_c=temp,
                           freezing_m=None, cloud_pct=(None, None, None))


def _paste(hour: int, temp: float, day: int = 25, **where) -> Forecast:
    """A one-reading paste at `hour` on the given September day, made at
    the synthetic alpine pass unless `where` says otherwise."""
    where = {"lat": LAT, "lon": LON, "ele_m": 1881.0, **where}
    return Forecast(rows=(_row(dt.datetime(2026, 9, day, hour), temp),),
                    **where)


def _check(paste: Forecast, models_path: Path, **kw):
    """The race is the whole of 25 September, so any reading that day counts."""
    return cross_check(paste, load_models(models_path, TZ),
                       dt.datetime(2026, 9, 25, 0), dt.datetime(2026, 9, 25, 23),
                       lat=LAT, lon=LON, tz_hours=TZ, **kw)


class TestLoadModels:
    def test_the_fixture_has_three_models_and_hourly_steps(self, alpine_models):
        assert alpine_models.names == ("gfs_seamless", "icon_seamless",
                                     "ecmwf_ifs025")
        assert alpine_models.temp_c.shape == (3, 73)
        assert alpine_models.time[0] == dt.datetime(2026, 9, 24, 0)
        assert alpine_models.time[-1] == dt.datetime(2026, 9, 27, 0)
        assert alpine_models.ele_m == 1900.0

    def test_a_reading_is_each_models_own_number(self, alpine_models):
        k = alpine_models.time.index(dt.datetime(2026, 9, 25, 13))
        vals = alpine_models.temp_c[:, k].tolist()
        assert vals[1] < vals[2] < vals[0]
        assert vals[0] > 10.0

    def test_times_are_moved_onto_the_plans_clock(self, tmp_path):
        """The file keeps the forecast point's clock; the plan keeps --tz.

        A plan on UTC+1 reading a file on UTC+2 must see every hour one
        earlier, or the check compares the paste with the wrong hour.
        """
        p = _three(tmp_path, "13:00", 1.0, 2.0, 3.0)
        assert load_models(p, 1.0).time == (dt.datetime(2026, 9, 25, 12),)
        assert load_models(p, 2.0).time == (dt.datetime(2026, 9, 25, 13),)

    def test_a_model_with_no_value_is_nan(self, tmp_path):
        p = _three(tmp_path, "13:00", 1.0, None, 3.0)
        assert math.isnan(float(load_models(p, TZ).temp_c[1, 0]))

    def test_the_plain_key_is_open_meteos_own_choice(self, tmp_path):
        p = _models_file(tmp_path, {"time": ["2026-09-25T13:00"],
                                    "temperature_2m": [4.0]})
        assert load_models(p, TZ).names == ("best_match",)

    def test_other_variables_are_not_models(self, tmp_path):
        p = _models_file(tmp_path, {"time": ["2026-09-25T13:00"],
                                    "temperature_2m_gfs_seamless": [4.0],
                                    "temperature_80m_gfs_seamless": [3.0],
                                    "wind_speed_10m_gfs_seamless": [9.0]})
        assert load_models(p, TZ).names == ("gfs_seamless",)

    def test_an_error_response_is_an_error(self, tmp_path):
        """Open-Meteo answers a bad request with a reason, not with data."""
        p = tmp_path / "models.json"
        p.write_text('{"error": true, "reason": "Latitude must be in range"}',
                     encoding="utf-8")
        with pytest.raises(ValueError, match="Latitude must be in range"):
            load_models(p, TZ)

    def test_a_file_that_is_not_json_says_which_file(self, tmp_path):
        """A page saved from the browser rather than the response itself."""
        p = tmp_path / "models.json"
        p.write_text("<html>Open-Meteo</html>", encoding="utf-8")
        with pytest.raises(ValueError, match="models.json"):
            load_models(p, TZ)

    def test_fahrenheit_is_refused(self, tmp_path):
        """A file fetched in Fahrenheit would disagree with every paste."""
        p = _models_file(tmp_path, {"time": ["2026-09-25T13:00"],
                                    "temperature_2m_gfs_seamless": [40.0]},
                         units={"temperature_2m_gfs_seamless": "°F"})
        with pytest.raises(ValueError, match="°F"):
            load_models(p, TZ)

    def test_a_file_with_no_temperatures_is_an_error(self, tmp_path):
        p = _models_file(tmp_path, {"time": ["2026-09-25T13:00"],
                                    "wind_speed_10m": [9.0]})
        with pytest.raises(ValueError, match="no temperature_2m"):
            load_models(p, TZ)


class TestTheSyntheticPaste:
    """The synthetic Windguru paste held against the synthetic models."""

    def test_it_disagrees_at_friday_midday(self, alpine_check):
        assert [r.time for r in alpine_check.disagreements] == [
            dt.datetime(2026, 9, 25, h) for h in (9, 11, 13, 15)]

    def test_the_worst_is_one_oclock(self, alpine_check):
        w = alpine_check.worst
        assert w.time == dt.datetime(2026, 9, 25, 13)
        assert w.paste_c == 1.0
        assert w.low_c > 10.0
        assert w.gap_c > DAY_TOLERANCE_C

    def test_only_the_readings_the_race_reads_are_checked(self, alpine_check):
        """Saturday midday is as wrong as Friday's, and nobody is running
        then. From the reading before the 08:00 start to the one after the
        06:00 finish, because the plan interpolates between them."""
        assert [r.time for r in alpine_check.readings] == (
            [dt.datetime(2026, 9, 25, h) for h in (7, 9, 11, 13, 15, 17, 19, 21)]
            + [dt.datetime(2026, 9, 26, h) for h in (3, 5, 7)])

    def test_the_readings_before_sunrise_and_after_sunset_are_dark(
            self, alpine_check):
        """Sunrise at the start is 07:09 on race day and sunset 19:11."""
        assert [r.light for r in alpine_check.readings] == (
            [False] + [True] * 6 + [False] * 4)
        assert {r.tolerance_c for r in alpine_check.readings if r.light} == {
            DAY_TOLERANCE_C}
        assert {r.tolerance_c for r in alpine_check.readings if not r.light} == {
            DARK_TOLERANCE_C}

    def test_every_reading_the_race_reads_is_checked(self, alpine_check):
        assert len(alpine_check.checked) == len(alpine_check.readings) == 11


def _fri(hour: int, minute: int = 0) -> dt.datetime:
    return dt.datetime(2026, 9, 25, hour, minute)


class TestDisagreementsBetween:
    """Which stretch of the plan a disagreement reaches. The plan reads the
    paste linearly between readings, so a reading shapes every moment from
    the one before it to the one after, and nothing past the paste's ends."""

    @staticmethod
    def hours(check, a, b):
        return [r.time.hour for r in check.disagreements_between(a, b)]

    def test_a_stretch_before_a_disagreement_is_reached_back_from_it(
            self, alpine_check):
        """09:30 to 10:00 is read between 09:00 and 11:00, and both 09:00 and 11:00 disagree."""
        assert self.hours(alpine_check, _fri(9, 30), _fri(10)) == [9, 11]

    def test_a_stretch_ending_at_the_reading_before_is_not(self, alpine_check):
        assert self.hours(alpine_check, _fri(6), _fri(7)) == []

    def test_a_stretch_starting_at_the_reading_after_is_not(self, alpine_check):
        assert self.hours(alpine_check, _fri(17), _fri(21)) == []

    def test_a_long_stretch_collects_every_disagreement(self, alpine_check):
        assert self.hours(alpine_check, _fri(8), _fri(20)) == [9, 11, 13, 15]

    def test_nothing_reaches_past_the_end_of_the_paste(self, tmp_path):
        """Outside the paste the plan has no weather at all, so there is
        nothing there for a disagreement to be wrong about."""
        c = _check(_paste(12, 1.0), _three(tmp_path, "12:00", 10.0, 11.0,
                                           12.0))
        assert self.hours(c, _fri(11), _fri(12)) == [12]
        assert self.hours(c, _fri(10), _fri(11)) == []
        assert self.hours(c, _fri(12, 30), _fri(14)) == []


class TestWhichWay:
    """Which side of the paste the models are on, because that is what a
    runner does something about: warmer means the cold may not come, colder
    means pack for it anyway."""

    def test_on_race_day_the_models_read_warmer(self, alpine_check):
        assert which_way(alpine_check.disagreements) == "warmer"

    def test_a_paste_above_the_models_has_them_colder(self, tmp_path):
        c = _check(_paste(12, 20.0), _three(tmp_path, "12:00", 10.0, 11.0,
                                            12.0))
        assert which_way(c.disagreements) == "colder"

    def test_both_ways_at_once_is_no_way(self, alpine_check):
        hot = dataclasses.replace(alpine_check.disagreements[0], paste_c=40.0)
        assert which_way((hot,) + alpine_check.disagreements[1:]) is None

    def test_no_disagreements_is_no_way(self):
        assert which_way(()) is None

    def test_a_paste_inside_the_models_is_no_way(self, tmp_path):
        c = _check(_paste(12, 11.0), _three(tmp_path, "12:00", 10.0, 11.0,
                                            12.0))
        assert which_way(c.readings) is None


class TestCrossCheck:
    def test_a_paste_inside_the_models_range_has_no_gap(self, tmp_path):
        p = _three(tmp_path, "12:00", 4.0, 8.0, 6.0)
        assert _check(_paste(12, 5.0), p).readings[0].gap_c == 0.0

    @pytest.mark.parametrize("paste,gap", [(9.5, 1.5), (1.0, 3.0)])
    def test_the_gap_is_to_the_nearer_edge(self, tmp_path, paste, gap):
        p = _three(tmp_path, "12:00", 4.0, 8.0, 6.0)
        assert _check(_paste(12, paste), p).readings[0].gap_c == pytest.approx(
            gap)

    def test_a_gap_beyond_the_daylight_tolerance_disagrees(self, tmp_path):
        p = _three(tmp_path, "12:00", 10.0, 11.0, 12.0)
        below = 10.0 - DAY_TOLERANCE_C
        assert _check(_paste(12, below - 0.1), p).disagreements
        assert not _check(_paste(12, below + 0.1), p).disagreements

    def test_the_same_gap_in_the_dark_does_not(self, tmp_path):
        """Models legitimately disagree more at night, when cold air pools
        in valleys each of them draws differently."""
        p = _three(tmp_path, "02:00", 10.0, 11.0, 12.0)
        c = _check(_paste(2, 10.0 - DAY_TOLERANCE_C - 0.1), p)
        assert not c.readings[0].light
        assert not c.disagreements
        assert _check(_paste(2, 10.0 - DARK_TOLERANCE_C - 0.1),
                      p).disagreements

    @pytest.mark.parametrize("tz,light", [(0.0, True), (TZ, False)])
    def test_daylight_is_on_the_plans_clock(self, tmp_path, tz, light):
        """Sunrise at this latitude/longitude on race day is 07:09 on UTC+2
        and 05:09 on UTC. A plan kept on UTC has its 06:00 in daylight, so a
        gap there is held to the daylight tolerance; judged on UTC+2 it would
        be before sunrise and pass."""
        p = _models_file(tmp_path, {
            "time": ["2026-09-25T06:00"],
            "temperature_2m_gfs_seamless": [10.0],
            "temperature_2m_icon_seamless": [11.0],
            "temperature_2m_ecmwf_ifs025": [12.0],
        }, offset_s=int(tz * 3600))
        c = cross_check(_paste(6, 10.0 - DAY_TOLERANCE_C - 0.1),
                        load_models(p, tz), dt.datetime(2026, 9, 25, 0),
                        dt.datetime(2026, 9, 25, 23), lat=LAT, lon=LON,
                        tz_hours=tz)
        assert c.readings[0].light == light
        assert bool(c.disagreements) == light

    def test_where_the_sun_never_crosses_the_horizon_the_wider_tolerance_applies(
            self, tmp_path):
        """Neither tolerance was measured there, and the wider one raises no
        alarm the data behind it cannot support."""
        c = cross_check(_paste(12, 0.0), load_models(
            _three(tmp_path, "12:00", 10.0, 11.0, 12.0), TZ),
            dt.datetime(2026, 9, 25, 0), dt.datetime(2026, 9, 25, 23),
            lat=-89.5, lon=0.0, tz_hours=TZ)
        assert not c.readings[0].light
        assert c.readings[0].tolerance_c == DARK_TOLERANCE_C

    def test_one_model_alone_does_not_check_a_reading(self, tmp_path):
        """A range needs two ends."""
        p = _three(tmp_path, "12:00", None, 30.0, None)
        c = _check(_paste(12, 0.0), p)
        assert len(c.readings) == 1
        assert c.checked == ()
        assert c.disagreements == ()
        assert c.worst is None

    def test_between_two_model_hours_the_models_are_read_in_between(
            self, tmp_path):
        """The paste's hours need not be the file's: a zone half an hour off
        UTC, or a file with three-hourly steps. The models are read at the
        paste's moment, as the plan reads the paste at its own."""
        p = _models_file(tmp_path, {
            "time": ["2026-09-25T12:00", "2026-09-25T14:00"],
            "temperature_2m_gfs_seamless": [10.0, 14.0],
            "temperature_2m_icon_seamless": [12.0, 16.0],
        })
        r = _check(_paste(13, 12.0), p).readings[0]
        assert (r.low_c, r.high_c) == (pytest.approx(12.0),
                                       pytest.approx(14.0))

    def test_the_models_are_carried_to_the_pastes_height(self, tmp_path):
        """10 C at 1,000 m is 3.5 C at 2,000 m at 6.5 C per km."""
        p = _three(tmp_path, "12:00", 10.0, 10.0, 10.0, ele=1000.0)
        c = _check(_paste(12, 3.5, ele_m=2000.0), p)
        assert c.readings[0].low_c == pytest.approx(3.5)
        assert c.readings[0].gap_c == pytest.approx(0.0)
        assert c.paste_ele_m == 2000.0

    def test_the_lapse_rate_is_the_one_asked_for(self, tmp_path):
        p = _three(tmp_path, "12:00", 10.0, 10.0, 10.0, ele=1000.0)
        c = _check(_paste(12, 3.5, ele_m=2000.0), p, lapse_c_per_km=5.0)
        assert c.readings[0].low_c == pytest.approx(5.0)

    def test_forecast_ele_overrides_the_files_height(self, tmp_path):
        p = _three(tmp_path, "12:00", 10.0, 10.0, 10.0, ele=1000.0)
        c = _check(_paste(12, 3.5, ele_m=2000.0), p, forecast_ele=1000.0)
        assert c.readings[0].low_c == pytest.approx(10.0)

    def test_an_unknown_paste_height_leaves_the_models_alone(self, tmp_path):
        """Nothing to carry them to; the paste is shown unadjusted too."""
        p = _three(tmp_path, "12:00", 10.0, 10.0, 10.0, ele=1000.0)
        c = _check(_paste(12, 3.5, ele_m=None), p)
        assert c.readings[0].low_c == pytest.approx(10.0)
        assert c.paste_ele_m is None

    def test_a_paste_that_misses_the_race_checks_nothing(self, tmp_path):
        p = _three(tmp_path, "12:00", 10.0, 11.0, 12.0)
        assert _check(_paste(12, -20.0, day=28), p).readings == ()

    def test_models_that_miss_the_race_check_nothing(self, tmp_path):
        """A file fetched for the wrong days is not a pass."""
        p = _three(tmp_path, "12:00", 10.0, 11.0, 12.0)
        c = _check(_paste(14, -20.0), p)
        assert len(c.readings) == 1
        assert c.checked == ()
        assert c.worst is None


class TestModelsUrl:
    def test_it_asks_for_the_point_the_height_and_the_days(self):
        assert models_url(46.2578, 10.5812, 1881.0, dt.date(2026, 9, 25),
                          dt.date(2026, 9, 26)) == (
            "https://api.open-meteo.com/v1/forecast?latitude=46.2578"
            "&longitude=10.5812&elevation=1881&hourly=temperature_2m"
            "&models=gfs_seamless,icon_seamless,ecmwf_ifs025&timezone=auto"
            "&start_date=2026-09-25&end_date=2026-09-26")

    def test_an_unknown_height_is_left_to_open_meteo(self):
        """Without one it reads its own terrain model at the point."""
        url = models_url(46.2578, 10.5812, None, dt.date(2026, 9, 25),
                         dt.date(2026, 9, 26))
        assert "elevation" not in url


class TestModelsUrlFor:
    START = dt.datetime(2026, 9, 25, 0)
    FINISH = dt.datetime(2026, 9, 25, 23)

    def test_the_race_day_paste_asks_for_its_own_point_and_the_race_days(
            self, alpine_forecast, alpine_plan, alpine_route):
        """The models are read where the paste was made, not where the race
        starts: it is the paste they are checking."""
        assert models_url_for(
            alpine_forecast, alpine_plan.start_time, alpine_plan.finish_time,
            lat=float(alpine_route.lat[0]), lon=float(alpine_route.lon[0]),
        ) == models_url(46.2, 7.5, 1900.0, dt.date(2026, 9, 25),
                        dt.date(2026, 9, 26))

    def test_the_days_are_those_of_the_readings_the_race_reads(self):
        """A start at half past midnight reads the reading before it, so the
        models have to include the day before."""
        paste = Forecast(rows=(_row(dt.datetime(2026, 9, 24, 23), 5.0),
                               _row(dt.datetime(2026, 9, 25, 2), 4.0)),
                         lat=LAT, lon=LON, ele_m=1881.0)
        url = models_url_for(paste, dt.datetime(2026, 9, 25, 0, 30),
                             dt.datetime(2026, 9, 25, 1, 30), lat=LAT, lon=LON)
        assert "start_date=2026-09-24&end_date=2026-09-25" in url

    def test_forecast_ele_is_the_height_asked_for(self):
        url = models_url_for(_paste(12, 5.0), self.START, self.FINISH,
                             lat=LAT, lon=LON, forecast_ele=1500.0)
        assert "elevation=1500&" in url

    def test_a_paste_with_no_location_is_read_at_the_course_start(self):
        url = models_url_for(_paste(12, 5.0, lat=None, lon=None, ele_m=None),
                             self.START, self.FINISH, lat=45.0, lon=7.0)
        assert url.startswith("https://api.open-meteo.com/v1/forecast?"
                              "latitude=45.0000&longitude=7.0000&hourly=")

    def test_a_paste_that_misses_the_race_has_nothing_to_fetch(self):
        assert models_url_for(_paste(12, 5.0, day=28), self.START, self.FINISH,
                              lat=LAT, lon=LON) is None
