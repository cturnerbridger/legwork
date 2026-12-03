"""GPX parsing and route geometry.

Pure measurement: no pacing model, no plotting. A `Route` is the course as
numbers — where it goes, how far, how steep.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

GPX_NS = {"g": "http://www.topografix.com/GPX/1/1"}


def gpx_ns_for(root: ET.Element) -> tuple[dict[str, str], str]:
    """Return ``(ns_map, prefix)`` matching the GPX root element's namespace.

    Handles GPX 1.1, GPX 1.0, and namespace-less exports uniformly.
    """
    if root.tag.startswith("{"):
        uri = root.tag[1:].split("}", 1)[0]
        return {"g": uri}, "g:"
    return {}, ""

#: IUGG mean earth radius, metres.
EARTH_RADIUS_M = 6_371_008.8

#: Points closer together than this are treated as duplicates and dropped.
#: Zero-length steps would otherwise produce infinite gradients.
MIN_STEP_M = 0.01

#: Default spacing for `Route.resample`, metres. Track points here are a
#: median of 3 m apart, which is far below the scale any terrain-speed model is
#: meaningful at: per-step gradients reach 15,600%. Anything non-linear in
#: gradient MUST run on a resampled profile, or noise dominates the result.
DEFAULT_RESAMPLE_M = 100.0

#: Target physical smoothing span in metres when `smooth_window` is auto-sized.
DEFAULT_SMOOTH_METRES = 35.0
DEFAULT_SMOOTH_SPARSE_M = 25.0
DEFAULT_SMOOTH_MAX_POINTS = 21

#: Centred moving-average window over elevation, in points, for ~3 m tracks.
#: Kept as a named constant; `Route.from_gpx` scales the default window by
#: median point spacing when `smooth_window=None`.
DEFAULT_SMOOTH_WINDOW = 11


def _auto_smooth_window(steps: np.ndarray) -> int:
    """Choose an odd moving-average window (~35 m) from median point spacing."""
    if len(steps) == 0:
        return 1
    median_step = float(np.median(steps))
    if median_step >= DEFAULT_SMOOTH_SPARSE_M or median_step <= 0.0:
        return 1
    w = int(round(DEFAULT_SMOOTH_METRES / median_step)) | 1
    return max(1, min(DEFAULT_SMOOTH_MAX_POINTS, w))


def haversine(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Great-circle distance in metres between two arrays of points."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlam = np.radians(lon2 - lon1)
    h = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average, with partial windows at the edges."""
    if window <= 1:
        return values.copy()
    return (
        pd.Series(values)
        .rolling(window, center=True, min_periods=1)
        .mean()
        .to_numpy()
    )


@dataclass(frozen=True)
class Resampled:
    """A route re-cut at fixed distance intervals.

    Keeps the original along-track distance axis, so total distance is
    preserved exactly rather than being shortened by chording across bends.

    Attributes:
        dist: Distance from the start, metres, evenly spaced but for the last.
        lat, lon, ele: Interpolated onto `dist`.
        step: Spacing to the previous point. ``step[0]`` is 0.
        gradient: Rise over run for the step arriving at each point.
    """

    dist: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    ele: np.ndarray
    step: np.ndarray
    gradient: np.ndarray

    def __len__(self) -> int:
        return len(self.dist)


@dataclass(frozen=True)
class Route:
    """A course as measured arrays. All arrays share the same length.

    Attributes:
        lat, lon: Position, degrees.
        ele: Elevation after smoothing, metres. Use this for climb figures.
        ele_raw: Elevation as recorded in the GPX, metres.
        dist: Cumulative distance from the start, metres. Monotonic.
        step: Distance from the previous point, metres. ``step[0]`` is 0.
        gradient: Rise over run, as a fraction. ``gradient[0]`` is 0.
        name: Track name from the GPX, if any.
    """

    lat: np.ndarray
    lon: np.ndarray
    ele: np.ndarray
    ele_raw: np.ndarray
    dist: np.ndarray
    step: np.ndarray
    gradient: np.ndarray
    name: str = ""

    def __len__(self) -> int:
        return len(self.lat)

    @property
    def total_distance(self) -> float:
        """Course length, metres."""
        return float(self.dist[-1])

    @property
    def total_ascent(self) -> float:
        """Total climb on the smoothed profile, metres."""
        return float(np.sum(np.diff(self.ele).clip(min=0)))

    @property
    def total_descent(self) -> float:
        """Total descent on the smoothed profile, metres."""
        return float(-np.sum(np.diff(self.ele).clip(max=0)))

    @property
    def total_ascent_raw(self) -> float:
        """Total climb before smoothing, metres. Inflated by GPS noise."""
        return float(np.sum(np.diff(self.ele_raw).clip(min=0)))

    @property
    def is_loop(self) -> bool:
        """True when the finish is within 100 m of the start."""
        gap = haversine(
            np.array([self.lat[0]]), np.array([self.lon[0]]),
            np.array([self.lat[-1]]), np.array([self.lon[-1]]),
        )[0]
        return bool(gap < 100)

    def resample(self, interval_m: float = DEFAULT_RESAMPLE_M) -> Resampled:
        """Re-cut the route at fixed distance intervals.

        Required before any calculation that is non-linear in gradient. The
        raw track's 3 m steps produce gradients up to 15,600%; Tobler's
        function is exponential in gradient, so on raw steps 99.5% of its
        modelled time comes from 1.7% of the distance. Jones-Ross is linear in
        elevation change and so is unaffected -- it does not need this.

        Args:
            interval_m: Target spacing. The final interval is shorter, so the
                finish lands exactly on the course distance.
        """
        if interval_m <= 0:
            raise ValueError("interval_m must be positive")

        grid = np.arange(0.0, self.dist[-1], interval_m)
        if grid[-1] < self.dist[-1]:
            grid = np.append(grid, self.dist[-1])

        lat = np.interp(grid, self.dist, self.lat)
        lon = np.interp(grid, self.dist, self.lon)
        ele = np.interp(grid, self.dist, self.ele)

        step = np.concatenate([[0.0], np.diff(grid)])
        gradient = np.zeros_like(grid)
        gradient[1:] = np.diff(ele) / step[1:]

        return Resampled(
            dist=grid, lat=lat, lon=lon, ele=ele, step=step, gradient=gradient
        )

    @classmethod
    def from_gpx(
        cls, path: str | Path, smooth_window: int | None = None
    ) -> Route:
        """Parse a GPX track.

        Reads ``<trkpt>`` elements only; waypoints and routes are ignored.
        Timestamps are not required — a planned route has none.

        Raises:
            ValueError: If the file contains no track points, or fewer than two
                distinct points once duplicates are dropped.
        """
        path = Path(path)
        root = ET.parse(path).getroot()
        ns, p = gpx_ns_for(root)

        lat, lon, ele = [], [], []
        for pt in root.iterfind(f".//{p}trkpt", ns):
            ele_el = pt.find(f"{p}ele", ns)
            lat.append(float(pt.get("lat")))
            lon.append(float(pt.get("lon")))
            ele.append(
                float(ele_el.text)
                if ele_el is not None and ele_el.text is not None
                else 0.0
            )

        if not lat:
            raise ValueError(f"{path.name} contains no track points")

        name_el = root.find(f".//{p}trk/{p}name", ns)
        name = name_el.text.strip() if name_el is not None and name_el.text else path.stem

        return cls._build(
            np.array(lat), np.array(lon), np.array(ele), smooth_window, name
        )

    @classmethod
    def _build(
        cls,
        lat: np.ndarray,
        lon: np.ndarray,
        ele_raw: np.ndarray,
        smooth_window: int | None,
        name: str,
    ) -> Route:
        if len(lat) < 2:
            raise ValueError("a route needs at least 2 points")

        # Drop duplicates before anything else, so no zero-length steps survive
        # into the gradient calculation.
        steps = haversine(lat[:-1], lon[:-1], lat[1:], lon[1:])
        keep = np.concatenate([[True], steps > MIN_STEP_M])
        lat, lon, ele_raw = lat[keep], lon[keep], ele_raw[keep]

        if len(lat) < 2:
            raise ValueError("a route needs at least 2 distinct points")

        step = np.concatenate([[0.0], haversine(lat[:-1], lon[:-1], lat[1:], lon[1:])])
        dist = np.cumsum(step)

        window = _auto_smooth_window(step[1:]) if smooth_window is None else smooth_window
        ele = _smooth(ele_raw, window)

        gradient = np.zeros_like(dist)
        gradient[1:] = np.diff(ele) / step[1:]

        return cls(
            lat=lat, lon=lon, ele=ele, ele_raw=ele_raw,
            dist=dist, step=step, gradient=gradient, name=name,
        )
