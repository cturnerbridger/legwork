"""Detection of the course's major climbs and descents.

A 94 km loop with 6,000 m of vertical is not a smooth ramp -- it is a handful
of named climbs with rolling ground between them. Finding those climbs turns
an undifferentiated elevation trace into something a runner can plan around.
"""
from __future__ import annotations

from dataclasses import dataclass

from .route import Route

#: Elevation reversal needed to end a run, metres. Below this, a dip is
#: treated as undulation within the same climb rather than its end. Without
#: hysteresis every minor bump would split a climb in two.
DEFAULT_NOISE_M = 25.0

#: Minimum vertical for a run to count as a major climb or descent, metres.
DEFAULT_MIN_GAIN_M = 150.0

#: Resample spacing for detection, metres. Coarse enough to ignore GPS wobble,
#: fine enough to place a climb's foot within a few hundred metres.
DETECTION_INTERVAL_M = 50.0


@dataclass(frozen=True)
class Climb:
    """A sustained climb or descent.

    Attributes:
        kind: "climb" or "descent".
        start_km, end_km: Position along the course.
        start_ele, end_ele: Elevation, metres.
        gain: Vertical change, metres. Always positive.
    """

    kind: str
    start_km: float
    end_km: float
    start_ele: float
    end_ele: float
    gain: float

    @property
    def length_km(self) -> float:
        return self.end_km - self.start_km

    @property
    def avg_gradient(self) -> float:
        """Mean gradient as a fraction. Negative for descents."""
        run = self.length_km * 1000.0
        if run <= 0:
            return 0.0
        return (self.end_ele - self.start_ele) / run

    @property
    def is_climb(self) -> bool:
        return self.kind == "climb"

    def hours_touched(self, segments) -> list[int]:
        """Indices of the plan segments this climb overlaps."""
        return [
            s.index
            for s in segments
            if s.start_km < self.end_km and s.end_km > self.start_km
        ]


def find_climbs(
    route: Route,
    min_gain_m: float = DEFAULT_MIN_GAIN_M,
    noise_m: float = DEFAULT_NOISE_M,
    interval_m: float = DETECTION_INTERVAL_M,
) -> list[Climb]:
    """Find the course's sustained climbs and descents.

    Walks the resampled profile tracking direction, and only reverses when the
    elevation turns back on itself by more than `noise_m`. Runs smaller than
    `min_gain_m` are discarded as undulation.

    Args:
        route: The course.
        min_gain_m: Minimum vertical to qualify.
        noise_m: Reversal needed to end a run.
        interval_m: Detection resolution.

    Returns:
        Climbs and descents in course order.
    """
    profile = route.resample(interval_m)
    dist, ele = profile.dist, profile.ele

    # Pass 1: find turning points with hysteresis, so undulation inside a long
    # climb does not fragment it. A running high AND a running low are both
    # tracked: with only one "current extreme" it collapses onto the current
    # point at the first dip and the threshold can never be crossed.
    pivots = [0]
    direction = 0
    hi_i = lo_i = 0

    def add_pivot(idx: int) -> None:
        if idx > pivots[-1]:
            pivots.append(idx)

    for i in range(1, len(ele)):
        if ele[i] > ele[hi_i]:
            hi_i = i
        if ele[i] < ele[lo_i]:
            lo_i = i

        if direction <= 0 and ele[i] - ele[lo_i] > noise_m:
            add_pivot(lo_i)          # the low we just turned away from
            direction = 1
            hi_i = i
        elif direction >= 0 and ele[hi_i] - ele[i] > noise_m:
            add_pivot(hi_i)          # the high we just turned away from
            direction = -1
            lo_i = i

    add_pivot(len(ele) - 1)

    # Pass 2: keep only runs big enough to matter.
    climbs = []
    for a, b in zip(pivots, pivots[1:]):
        if b <= a:
            continue
        change = ele[b] - ele[a]
        if abs(change) < min_gain_m:
            continue
        climbs.append(
            Climb(
                kind="climb" if change > 0 else "descent",
                start_km=float(dist[a]) / 1000.0,
                end_km=float(dist[b]) / 1000.0,
                start_ele=float(ele[a]),
                end_ele=float(ele[b]),
                gain=float(abs(change)),
            )
        )
    return climbs
