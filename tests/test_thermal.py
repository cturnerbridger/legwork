"""Temperature at a height, and how cold it feels in the wind."""
from __future__ import annotations

import numpy as np
import pytest

from legwork_ultra.thermal import (DRY_ADIABATIC_C_PER_KM, KT_TO_KMH,
                              STANDARD_LAPSE_C_PER_KM, WIND_CHILL_MAX_C,
                              WIND_CHILL_MIN_KMH, feels_like_c, lapse_adjust,
                              wind_chill_c)


class TestLapseAdjust:
    def test_one_kilometre_up_is_one_lapse_rate_colder(self):
        assert float(lapse_adjust(5.0, 1000.0, 2000.0)) == pytest.approx(-1.5)

    def test_below_the_forecast_point_is_warmer(self):
        assert float(lapse_adjust(5.0, 1881.0, 881.0)) == pytest.approx(11.5)

    def test_no_height_difference_changes_nothing(self):
        assert float(lapse_adjust(3.0, 1881.0, 1881.0)) == pytest.approx(3.0)

    def test_the_rate_is_an_argument(self):
        assert float(lapse_adjust(0.0, 0.0, 1000.0, 9.8)) == pytest.approx(-9.8)

    def test_it_applies_per_sample(self):
        got = lapse_adjust(np.array([0.0, 0.0]), 1000.0,
                           np.array([0.0, 2000.0]))
        assert got.tolist() == pytest.approx([6.5, -6.5])

    def test_the_default_is_the_standard_atmosphere(self):
        assert STANDARD_LAPSE_C_PER_KM == 6.5
        assert DRY_ADIABATIC_C_PER_KM == 9.8

    @pytest.mark.parametrize("rate", [-0.1, 9.9])
    def test_lapse_rate_outside_bounds_raises(self, rate):
        with pytest.raises(ValueError):
            lapse_adjust(5.0, 1000.0, 2000.0, rate)

    @pytest.mark.parametrize("rate", [0.0, 9.8])
    def test_lapse_rate_at_bounds_accepted(self, rate):
        res = lapse_adjust(5.0, 1000.0, 2000.0, rate)
        assert np.isfinite(res)


class TestWindChill:
    @pytest.mark.parametrize("temp,wind,expected", [
        (0.0, 10.0, -3),
        (5.0, 20.0, 1),
        (-10.0, 30.0, -20),
    ])
    def test_it_matches_the_published_table(self, temp, wind, expected):
        """Environment Canada's table rounds to whole degrees, so this does."""
        assert round(float(wind_chill_c(temp, wind))) == expected

    def test_knots_convert_at_the_nautical_mile(self):
        assert KT_TO_KMH == 1.852


class TestFeelsLike:
    def test_inside_the_domain_it_is_the_wind_chill(self):
        assert float(feels_like_c(0.0, 10.0)) == pytest.approx(
            float(wind_chill_c(0.0, 10.0)))

    def test_above_ten_degrees_it_is_the_air_temperature(self):
        """No heat index either: the forecast carries no humidity."""
        assert float(feels_like_c(10.1, 40.0)) == pytest.approx(10.1)

    def test_in_still_air_it_is_the_air_temperature(self):
        assert float(feels_like_c(-5.0, 4.7)) == pytest.approx(-5.0)

    def test_the_domain_edges_are_the_published_ones(self):
        assert WIND_CHILL_MAX_C == 10.0
        assert WIND_CHILL_MIN_KMH == 4.8

    def test_it_never_feels_warmer_than_the_air(self):
        t, v = np.meshgrid(np.arange(-30.0, 20.5, 0.5),
                           np.arange(0.0, 100.5, 0.5))
        assert np.all(feels_like_c(t, v) <= t + 1e-9)

    def test_an_unknown_temperature_stays_unknown(self):
        """NaN is a point the forecast does not reach. It must not quietly
        become a number."""
        assert np.isnan(float(feels_like_c(np.nan, 20.0)))

    def test_an_unknown_wind_stays_unknown(self):
        assert np.isnan(float(feels_like_c(5.0, np.nan)))
