"""The Jones-Ross pacing model and hour-by-hour segmentation.

The model's job is not to predict your finish time -- you have already chosen
that. Its job is to *distribute* a fixed target across the course, so that the
distance covered in each hour reflects the terrain in that hour.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, replace

import numpy as np

from .route import DEFAULT_RESAMPLE_M, Route


def tobler_kmh(gradient: np.ndarray) -> np.ndarray:
    """Tobler's hiking function: walking speed in km/h at a given gradient.

    Peaks slightly downhill (-5%), which is its signature. Used here only as an
    independent comparison against Jones-Ross, never as the primary model.
    """
    return 6.0 * np.exp(-3.5 * np.abs(gradient + 0.05))


@dataclass(frozen=True)
class JonesRoss:
    """Jones-Ross pacing parameters.

        Time = Distance/FlatSpeed + Ascent/ClimbRate + Descent/DescentRate

    Devised by Kingsley Jones and Stephen Ross for the Vertebrate Publishing
    *Tour du Mont Blanc* guidebook (2020). Unlike Naismith, descent is a term
    in its own right rather than free.

    The three rates are deliberately quantities a runner can self-assess from
    training data, which is the reason this model was chosen over Tobler.

    Attributes:
        flat_kmh: Speed on flat ground, km/h.
        climb_mh: Vertical ascent rate, metres/hour.
        descent_mh: Vertical descent rate, metres/hour.
    """

    flat_kmh: float
    climb_mh: float
    descent_mh: float

    def __post_init__(self) -> None:
        if min(self.flat_kmh, self.climb_mh, self.descent_mh) <= 0:
            raise ValueError("all Jones-Ross rates must be positive")

    def leg_seconds(
        self, distance_m: float, ascent_m: float, descent_m: float
    ) -> float:
        """Time for a leg, in seconds. The three terms are additive."""
        return 3600.0 * (
            distance_m / (1000.0 * self.flat_kmh)
            + ascent_m / self.climb_mh
            + descent_m / self.descent_mh
        )

    def step_seconds(
        self, distance_m: np.ndarray, delta_ele: np.ndarray
    ) -> np.ndarray:
        """Vectorised per-step time, in seconds."""
        return 3600.0 * (
            distance_m / (1000.0 * self.flat_kmh)
            + np.clip(delta_ele, 0, None) / self.climb_mh
            + np.clip(-delta_ele, 0, None) / self.descent_mh
        )

    def scaled(self, factor: float) -> JonesRoss:
        """All three rates multiplied by `factor`, preserving their ratios."""
        return JonesRoss(
            self.flat_kmh * factor,
            self.climb_mh * factor,
            self.descent_mh * factor,
        )


#: Reference mountain-runner parameters.
#:
#: REVERSE-ENGINEERED, NOT PUBLISHED. The real Jones-Ross coefficients are not
#: available in extractable text -- they live in an image on the Icicle
#: Mountaineering page and in the printed guidebook. These are backed out from
#: the published mountain-runner total for the Tour du Mont Blanc (32h45 over
#: 169 km), assuming ~10,000 m of ascent and the published note that mountain
#: runners "descend twice as fast as they climb". The TMB ascent figure itself
#: varies by source. Treat as a starting shape, not as authority.
MOUNTAIN_RUNNER = JonesRoss(flat_kmh=11.0, climb_mh=900.0, descent_mh=1800.0)


#: What two studies of long mountain races measured, as a fraction: the least
#: slowing is Kerherve and others' 14% on climbs, the most is Genitrini and
#: others' 97% for the whole field. The report says whether a setting sits
#: inside this range, and its tests read the same two numbers.
MEASURED_SLOWDOWN = (0.14, 0.97)


@dataclass(frozen=True)
class FatigueCurve:
    """Linear decay of speed across the race, set by one number.

    BORROWED, NOT FITTED. The available race results contain finish times only
    -- no checkpoint splits -- so nothing here can be fitted to a runner. The
    default sits inside what two published studies measured; the report says
    so, and says which.

    The setting is how much longer the same ground takes at the finish than at
    the start. With X = slowdown the speed multiplier runs from 2(1+X)/(2+X)
    at the gun to 2/(2+X) at the finish, so start/end = 1+X and the two
    average 1.0: fatigue redistributes effort without changing the total.
    X = 3/11 gives 1.12 and 0.88, the curve this replaced.

    Attributes:
        slowdown: As a fraction, so 0.27 is 27%. Zero turns fatigue off. Must
            be finite and not negative; there is no upper bound, because the
            engine refuses only what it cannot compute.
    """

    slowdown: float = 0.27

    def __post_init__(self) -> None:
        if not (math.isfinite(self.slowdown) and self.slowdown >= 0):
            raise ValueError("the fatigue slowdown must be zero or more")

    @property
    def start(self) -> float:
        """Speed multiplier at the start line."""
        return 2.0 * (1.0 + self.slowdown) / (2.0 + self.slowdown)

    @property
    def end(self) -> float:
        """Speed multiplier at the finish."""
        return 2.0 / (2.0 + self.slowdown)

    def speed_factor(self, fraction: np.ndarray) -> np.ndarray:
        """Speed multiplier at a given fraction of elapsed race time."""
        return self.start + (self.end - self.start) * fraction


def climb_ratio(ascent: float, descent: float) -> float:
    """Share of a stretch's vertical that is upward, 0 to 1.

    Zero vertical yields 0.5 -- flat ground is neither, and 0.5 is the label
    boundary between climb- and descent-dominant.
    """
    vertical = ascent + descent
    if vertical <= 0:
        return 0.5
    return ascent / vertical


def terrain_label(ascent: float, descent: float) -> str:
    """Short human label for the character of a stretch of course.

    Lives at module level rather than on `Segment` because the fuelling plan
    partitions the course by aid station instead of by hour and needs the same
    six labels from the same thresholds. Two copies of these numbers would
    drift.
    """
    vertical = ascent + descent
    if vertical < 150:
        return "Rolling / runnable"
    ratio = climb_ratio(ascent, descent)
    if ratio > 0.75:
        return "Sustained climb"
    if ratio < 0.25:
        return "Sustained descent"
    if ratio > 0.55:
        return "Climb-dominant"
    if ratio < 0.45:
        return "Descent-dominant"
    return "Mixed up-and-down"


@dataclass(frozen=True)
class Segment:
    """One hour of the plan.

    Times are nominal hour boundaries: the plan's claim is "by 09:00 you should
    be at km 3.4". Distances come from an exact partition of the track's steps,
    so per-segment figures sum to the course totals.
    """

    index: int
    start_seconds: float
    end_seconds: float
    start_clock: dt.datetime
    end_clock: dt.datetime
    start_km: float
    end_km: float
    start_ele: float
    end_ele: float
    ascent: float
    descent: float
    i0: int
    i1: int

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds

    @property
    def distance_km(self) -> float:
        return self.end_km - self.start_km

    @property
    def net_ele(self) -> float:
        return self.end_ele - self.start_ele

    @property
    def avg_pace_kmh(self) -> float:
        return self.distance_km / (self.duration_seconds / 3600.0)

    @property
    def climb_ratio(self) -> float:
        return climb_ratio(self.ascent, self.descent)

    @property
    def terrain(self) -> str:
        """Short human label for the character of this hour."""
        return terrain_label(self.ascent, self.descent)


@dataclass(frozen=True)
class Plan:
    """A calibrated pacing plan.

    Attributes:
        route: The course the plan is for.
        segments: One per hour of the target.
        model: The calibrated Jones-Ross parameters actually used.
        reference_model: The uncalibrated starting parameters.
        scale: Factor applied to `reference_model` to hit the target.
        fatigue: The fatigue curve used.
        cumulative_seconds: Modelled elapsed time at each track point.
        total_seconds: Modelled total, equal to the target when calibrated.
        start_time: Race start.
        tobler_km_at_hour: Distance reached at each hour under Tobler's
            function, scaled to the same target. The comparison ghost line.
    """

    route: Route
    segments: list[Segment]
    model: JonesRoss
    reference_model: JonesRoss
    scale: float
    fatigue: FatigueCurve
    cumulative_seconds: np.ndarray
    total_seconds: float
    start_time: dt.datetime
    tobler_km_at_hour: np.ndarray | None = None

    @property
    def target_hours(self) -> float:
        return self.total_seconds / 3600.0

    @property
    def finish_time(self) -> dt.datetime:
        return self.start_time + dt.timedelta(seconds=self.total_seconds)


def _slowed(base: np.ndarray, fatigue: FatigueCurve) -> np.ndarray:
    """Per-step seconds with fatigue applied, from the unfatigued seconds.

    Fatigue is indexed on the fraction of *base* time elapsed, so it can be
    applied in a single pass rather than solved iteratively. Shared by the plan
    and the Tobler comparison line, so both are slowed the same way.
    """
    cum_base = np.cumsum(base)
    fraction = cum_base / cum_base[-1] if cum_base[-1] > 0 else cum_base
    return base / fatigue.speed_factor(fraction)


def _accumulate(
    route: Route, model: JonesRoss, fatigue: FatigueCurve
) -> np.ndarray:
    """Cumulative modelled seconds at each track point, before calibration."""
    delta_ele = np.diff(route.ele)
    base = model.step_seconds(route.step[1:], delta_ele)
    return np.concatenate([[0.0], np.cumsum(_slowed(base, fatigue))])


def _tobler_km_at_hours(
    route: Route,
    hour_marks: np.ndarray,
    target_seconds: float,
    interval_m: float = DEFAULT_RESAMPLE_M,
    fatigue: FatigueCurve | None = None,
) -> np.ndarray:
    """Distance reached at each hour mark under Tobler, scaled to the target.

    Runs on a resampled profile. Tobler is exponential in gradient, so on the
    raw 3 m track steps noise does not average out -- it compounds, and the
    model returns thousands of hours. See `Route.resample`.

    `fatigue` slows the line exactly as the plan is slowed, indexed on Tobler's
    own base-time fraction. Here `None` means *unslowed*, unlike `build_plan`,
    where `None` means the default curve; the plan always passes its own.
    """
    profile = route.resample(interval_m)
    speed_ms = tobler_kmh(profile.gradient[1:]) * 1000.0 / 3600.0
    seconds = profile.step[1:] / np.clip(speed_ms, 1e-6, None)
    if fatigue is not None:
        seconds = _slowed(seconds, fatigue)
    cumulative = np.concatenate([[0.0], np.cumsum(seconds)])
    cumulative *= target_seconds / cumulative[-1]
    return np.interp(hour_marks, cumulative, profile.dist) / 1000.0


def build_plan(
    route: Route,
    target_hours: float | None = 22.0,
    start_time: dt.datetime | None = None,
    model: JonesRoss = MOUNTAIN_RUNNER,
    fatigue: FatigueCurve | None = None,
    segment_seconds: float = 3600.0,
) -> Plan:
    """Build an hour-by-hour pacing plan.

    Args:
        route: The course.
        target_hours: Target finish time. The model is scaled so its total
            matches exactly. Pass None to use `model` as given, uncalibrated.
        start_time: Race start, for clock times. Defaults to midnight today.
        model: Reference Jones-Ross parameters. Only their *ratios* survive
            calibration -- the target sets the absolute scale.
        fatigue: Speed decay across the race, applied to the Tobler comparison
            line too. Defaults to `FatigueCurve()`, 27%.
        segment_seconds: Segment length. One hour by default.

    Returns:
        A calibrated `Plan`.
    """
    if start_time is None:
        start_time = dt.datetime.combine(dt.date.today(), dt.time())
    if fatigue is None:
        fatigue = FatigueCurve()

    cumulative = _accumulate(route, model, fatigue)
    raw_total = float(cumulative[-1])

    if target_hours is None:
        scale, total_seconds = 1.0, raw_total
    else:
        total_seconds = float(target_hours) * 3600.0
        scale = raw_total / total_seconds
        cumulative = cumulative / scale

    calibrated = model.scaled(scale)

    n_segments = max(1, math.ceil(total_seconds / segment_seconds - 1e-9))

    # Assign every step to exactly one segment, so per-segment ascent and
    # distance sum to the course totals with no double-counting at boundaries.
    step_time = cumulative[1:]
    bucket = np.clip(
        np.floor(step_time / segment_seconds).astype(int), 0, n_segments - 1
    )
    delta_ele = np.diff(route.ele)

    segments: list[Segment] = []
    for k in range(n_segments):
        in_seg = np.flatnonzero(bucket == k)
        if len(in_seg):
            i0, i1 = int(in_seg[0]), int(in_seg[-1]) + 1
            ascent = float(np.sum(delta_ele[in_seg].clip(min=0)))
            descent = float(-np.sum(delta_ele[in_seg].clip(max=0)))
        else:
            # An empty segment can only happen at the tail; pin it to the end.
            i0 = i1 = len(route) - 1
            ascent = descent = 0.0

        start_s = k * segment_seconds
        end_s = min((k + 1) * segment_seconds, total_seconds)
        segments.append(
            Segment(
                index=k + 1,
                start_seconds=start_s,
                end_seconds=end_s,
                start_clock=start_time + dt.timedelta(seconds=start_s),
                end_clock=start_time + dt.timedelta(seconds=end_s),
                start_km=float(route.dist[i0]) / 1000.0,
                end_km=float(route.dist[i1]) / 1000.0,
                start_ele=float(route.ele[i0]),
                end_ele=float(route.ele[i1]),
                ascent=ascent,
                descent=descent,
                i0=i0,
                i1=i1,
            )
        )

    hour_marks = np.array([s.end_seconds for s in segments])
    tobler_km = _tobler_km_at_hours(route, hour_marks, total_seconds,
                                    fatigue=fatigue)

    return Plan(
        route=route,
        segments=segments,
        model=calibrated,
        reference_model=model,
        scale=scale,
        fatigue=fatigue,
        cumulative_seconds=cumulative,
        total_seconds=total_seconds,
        start_time=start_time,
        tobler_km_at_hour=tobler_km,
    )
