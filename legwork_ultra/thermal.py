"""Temperature at a height, and how cold it feels in the wind.

Pure functions on floats or arrays. Nothing here knows about Windguru, a course
or a race: `weather.py` supplies the numbers and `conditions.py` decides where
on the course to apply them.
"""
from __future__ import annotations

import numpy as np

#: The International Standard Atmosphere's environmental lapse rate. An
#: assumption, not a measurement, labelled as one wherever it appears: the real
#: rate moves with the air mass and the hour, and on a clear still night a valley
#: can invert it altogether.
STANDARD_LAPSE_C_PER_KM = 6.5

#: The dry adiabatic rate. An average over a column of air cannot fall faster
#: than this without the column overturning, so it is the ceiling for any lapse
#: rate the command line accepts.
DRY_ADIABATIC_C_PER_KM = 9.8

#: Windguru prints knots; the wind chill formula wants km/h.
KT_TO_KMH = 1.852

#: The JAG/TI wind chill formula is defined only at or below this temperature...
WIND_CHILL_MAX_C = 10.0

#: ...and at or above this wind speed, measured at 10 m.
WIND_CHILL_MIN_KMH = 4.8


def lapse_adjust(temp_c, from_ele_m: float, to_ele_m,
                 lapse_c_per_km: float = STANDARD_LAPSE_C_PER_KM) -> np.ndarray:
    """A temperature measured at one height, carried to another.

    Colder going up, warmer going down, by `lapse_c_per_km` for every
    kilometre of difference. Linear, so it is exact to apply per sample.
    """
    if not (0.0 <= lapse_c_per_km <= DRY_ADIABATIC_C_PER_KM):
        raise ValueError(
            f"lapse rate {lapse_c_per_km} C/km is outside the valid range "
            f"0 to {DRY_ADIABATIC_C_PER_KM} C/km"
        )
    to_ele = np.asarray(to_ele_m, dtype=float)
    return np.asarray(temp_c, dtype=float) - (
        lapse_c_per_km * (to_ele - from_ele_m) / 1000.0)


def wind_chill_c(temp_c, wind_kmh) -> np.ndarray:
    """The 2001 JAG/TI wind chill index in C, with no domain check.

    `wind_kmh` is the 10 m wind. The formula already reduces that to face
    height and already assumes a person walking into it at 4.8 km/h, so neither
    correction is applied here: adding the runner's own speed would count it
    twice.
    """
    t = np.asarray(temp_c, dtype=float)
    v16 = np.power(np.maximum(np.asarray(wind_kmh, dtype=float), 0.0), 0.16)
    return 13.12 + 0.6215 * t - 11.37 * v16 + 0.3965 * t * v16


def feels_like_c(temp_c, wind_kmh) -> np.ndarray:
    """Wind chill inside the formula's domain, the air temperature outside it.

    Above 10 C there is no chill to speak of, and there is no heat index
    either, because the forecast carries no humidity. Below 4.8 km/h the
    formula is not defined. NaN in, NaN out: a point the forecast does not
    reach stays unknown rather than becoming the air temperature.
    """
    t = np.asarray(temp_c, dtype=float)
    v = np.asarray(wind_kmh, dtype=float)
    inside = (t <= WIND_CHILL_MAX_C) & (v >= WIND_CHILL_MIN_KMH)
    res = np.where(inside, wind_chill_c(t, v), t)
    return np.where(np.isnan(t) | np.isnan(v), np.nan, res)
