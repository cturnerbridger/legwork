"""Aid stations from GPX waypoints, and the legs between refuelling points.

A `<wpt>` block is where an organiser records the things a pacing model cannot
measure: what is available at each stop, and when it closes. There is no
standard for any of it, so this module reads one convention -- a comma-separated
capability list in `<cmt>`, with a time gate written in prose -- and is
deliberately forgiving about the rest.

Nothing here is specific to one race. What *is* specific is the vocabulary: the
tokens below are the ones this organiser writes. An unrecognised token is kept
verbatim rather than dropped, so a new facility shows up in the report as itself
instead of vanishing.

The legs are the point of the module. A leg is the stretch between two places
you can do a particular thing -- eat, or meet your crew -- and it is the unit a
fuelling plan is built on, because it is the span you have to carry across.
"""
from __future__ import annotations

import csv
import datetime as dt
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .pacing import Plan, terrain_label
from .route import Route, gpx_ns_for, haversine
from .solar import dark_fraction

#: Timing point: the chip mat. Every staffed station has one.
TIMING = "Timing"
#: Food and drink are available. This is the capability legs are cut on.
FOOD = "Food"
#: Indoors, or at least out of the wind.
SHELTER = "Shelter"
#: Crew may hand over kit. The drop-bag boundary.
CREW = "Crew"
#: A bed, or a mat on a floor.
SLEEPING = "Sleeping"
#: A cut-off applies here. Derived from the gate token, not written as a word.
GATE = "Gate"

#: Spellings seen in the wild, mapped onto the constants above. Compared
#: case-folded with whitespace collapsed. `Crew Access` is this organiser's
#: phrasing; the rest of the code asks for `Crew`.
CAPABILITY_ALIASES = {
    "timing": TIMING,
    "food": FOOD,
    "water": FOOD,
    "shelter": SHELTER,
    "crew": CREW,
    "crew access": CREW,
    "sleeping": SLEEPING,
    "sleep": SLEEPING,
}

_GATE_TOKEN = re.compile(r"time\s*gate", re.IGNORECASE)
_GATE_BODY = re.compile(r"time\s*gate\s*\(([^)]*)\)", re.IGNORECASE)
#: An optional weekday then `H:MM` or `HH:MM`, matched against the whole gate
#: body. Anchored so that `Sat 25:99` matches and is then rejected on range,
#: while `Sat` alone never matches at all.
_GATE_TIME = re.compile(r"(?:([A-Za-z]+)\.?\s+)?(\d{1,2}):(\d{2})")

_WEEKDAYS = {
    "mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6,
}


def parse_capabilities(comment: str | None) -> frozenset[str]:
    """Capabilities named in a waypoint comment.

    Unknown tokens are kept as written: the alternative is to silently lose the
    only record that a facility exists. A time gate contributes `GATE` and
    nothing else -- in particular it does not imply food, which is why a bare
    timing point with a cut-off is not treated as somewhere to refill.
    """
    if not comment or not comment.strip():
        return frozenset()

    caps: set[str] = set()
    for raw in comment.split(","):
        token = " ".join(raw.split())
        if not token:
            continue
        if _GATE_TOKEN.search(token):
            caps.add(GATE)
            continue
        caps.add(CAPABILITY_ALIASES.get(token.casefold(), token))
    return frozenset(caps)


def parse_gate(
    comment: str | None,
    start: dt.datetime,
    *,
    allow_bare: bool = False,
) -> dt.datetime | None:
    """Resolve a `Time Gate (Sat 03:30)` comment against the race start.

    A weekday is read as the next occurrence on or after the start date, so a
    gate is always ahead of the gun even when the race runs over midnight. A
    bare time with no weekday rolls forward a day if it has already passed.

    When `allow_bare` is True (e.g. a dedicated `cutoff` column in
    `stations.csv`), a standalone `"Sat 03:30"` or `"03:30"` is accepted
    without needing the `Time Gate (...)` wrapper.

    Anything unparseable returns None rather than raising. A malformed cut-off
    is worth losing; it is not worth losing the report for.
    """
    if not comment or not comment.strip():
        return None
    body = _GATE_BODY.search(comment)
    if body is not None:
        raw_time = body.group(1).strip()
    elif allow_bare:
        raw_time = comment.strip()
    else:
        return None

    match = _GATE_TIME.fullmatch(raw_time)
    if match is None:
        return None

    day_name, hh, mm = match.group(1), int(match.group(2)), int(match.group(3))
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return None

    time_of_day = dt.time(hh, mm)
    if day_name is None:
        when = dt.datetime.combine(start.date(), time_of_day)
        if when < start:
            when += dt.timedelta(days=1)
        return when

    weekday = _WEEKDAYS.get(day_name[:3].casefold())
    if weekday is None:
        return None
    ahead = (weekday - start.weekday()) % 7
    return dt.datetime.combine(
        start.date() + dt.timedelta(days=ahead), time_of_day
    )


@dataclass(frozen=True)
class Waypoint:
    """A `<wpt>` exactly as the file gives it, before any interpretation."""

    lat: float
    lon: float
    name: str
    comment: str
    kind: str


def parse_waypoints(path: str | Path) -> list[Waypoint]:
    """Read the `<wpt>` block. Returns [] for a file that has none.

    Elevation is deliberately not read. Waypoints in some course exports carry
    `<ele>0.0</ele>`, which would put mountain aid stations at sea level; the
    track knows the real height and `load_stations` takes it from there.
    """
    root = ET.parse(Path(path)).getroot()
    ns, p = gpx_ns_for(root)

    points = []
    for wpt in root.iterfind(f".//{p}wpt", ns):
        def text(tag: str) -> str:
            el = wpt.find(f"{p}{tag}", ns)
            return el.text.strip() if el is not None and el.text else ""

        points.append(
            Waypoint(
                lat=float(wpt.get("lat")),
                lon=float(wpt.get("lon")),
                name=text("name"),
                comment=text("cmt") or text("desc"),
                kind=text("type"),
            )
        )
    return points


@dataclass(frozen=True)
class Station:
    """A waypoint snapped onto the course.

    Attributes:
        name: The organiser's name, verbatim.
        lat: Waypoint latitude, as given.
        lon: Waypoint longitude, as given.
        kind: The `<type>` field, displayed but never interpreted -- it is free
            text, and on this course a hut marked GENERIC has food while a point
            marked AID STATION has none.
        capabilities: What is available here.
        comment: The raw `<cmt>`, kept so the report can show what was parsed.
        index: Nearest track point.
        km: Distance along the course to that point.
        ele: Elevation of that point, from the track.
        snap_error_m: How far the waypoint sits off the line.
        gate: Cut-off time, if one was published and could be parsed.
        eta_seconds: Modelled elapsed time on arrival, if a plan was given.
        eta: The same as a clock time.
    """

    name: str
    lat: float
    lon: float
    kind: str
    capabilities: frozenset[str]
    comment: str
    index: int
    km: float
    ele: float
    snap_error_m: float
    gate: dt.datetime | None = None
    eta_seconds: float | None = None
    eta: dt.datetime | None = None

    def has(self, capability: str) -> bool:
        return capability in self.capabilities

    @property
    def gate_margin_seconds(self) -> float | None:
        """Slack against the cut-off: positive is time in hand."""
        if self.gate is None or self.eta is None:
            return None
        return (self.gate - self.eta).total_seconds()


def load_stations(
    gpx: str | Path, route: Route, plan: Plan | None = None
) -> list[Station]:
    """Waypoints from `gpx`, snapped to `route`, ordered along the course.

    Snapping is by great-circle distance to the nearest track point. On the
    reference course every waypoint is already coincident with a vertex, but a
    hand-placed one will not be, and a station 40 m off the line still belongs
    to the kilometre it sits at.

    Gates and ETAs need a race date and a clock, so both come from `plan`.
    Without one the geometry is still resolved and both are None.
    """
    stations = []
    for wpt in parse_waypoints(gpx):
        distances = haversine(wpt.lat, wpt.lon, route.lat, route.lon)
        i = int(np.argmin(distances))

        eta_seconds = eta = gate = None
        if plan is not None:
            eta_seconds = float(plan.cumulative_seconds[i])
            eta = plan.start_time + dt.timedelta(seconds=eta_seconds)
            gate = parse_gate(wpt.comment, plan.start_time)

        stations.append(
            Station(
                name=wpt.name,
                lat=wpt.lat,
                lon=wpt.lon,
                kind=wpt.kind,
                capabilities=parse_capabilities(wpt.comment),
                comment=wpt.comment,
                index=i,
                km=float(route.dist[i]) / 1000.0,
                ele=float(route.ele[i]),
                snap_error_m=float(distances[i]),
                gate=gate,
                eta_seconds=eta_seconds,
                eta=eta,
            )
        )

    return sorted(stations, key=lambda s: s.km)


def load_stations_csv(
    path: str | Path, route: Route, plan: Plan | None = None
) -> list[Station]:
    """Load aid stations from a CSV file (`name, km, capabilities, cutoff`).

    Placing a station by `km` snaps directly along `route.dist`, which avoids
    collapsing repeated passes on out-and-back or lapped courses. When `km` is
    blank, `lat` and `lon` are used instead. Blank `capabilities` defaults to
    `Food`.
    """
    p = Path(path)
    stations: list[Station] = []
    with p.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"{p}: empty stations CSV")
        headers = [h.strip() for h in reader.fieldnames]
        reader.fieldnames = headers
        if "name" not in headers:
            raise ValueError(f"{p}: missing required 'name' column")

        for line_no, raw in enumerate(reader, start=2):
            row = {k: (v or "").strip() for k, v in raw.items() if k is not None}
            if not any(row.values()):
                continue
            name = row.get("name", "")
            if not name:
                raise ValueError(f"{p}:{line_no}: station name is blank")

            km_raw = row.get("km", "")
            lat_raw = row.get("lat", "")
            lon_raw = row.get("lon", "")
            if km_raw:
                try:
                    target_m = float(km_raw) * 1000.0
                except ValueError as err:
                    raise ValueError(
                        f"{p}:{line_no}: invalid km {km_raw!r}"
                    ) from err
                diffs = np.abs(route.dist - target_m)
                i = int(np.argmin(diffs))
                snap_err = float(diffs[i])
                lat = float(route.lat[i])
                lon = float(route.lon[i])
            elif lat_raw and lon_raw:
                try:
                    lat, lon = float(lat_raw), float(lon_raw)
                except ValueError as err:
                    raise ValueError(
                        f"{p}:{line_no}: invalid lat/lon ({lat_raw!r}, {lon_raw!r})"
                    ) from err
                distances = haversine(lat, lon, route.lat, route.lon)
                i = int(np.argmin(distances))
                snap_err = float(distances[i])
            else:
                raise ValueError(
                    f"{p}:{line_no}: station {name!r} needs either 'km' or 'lat'+'lon'"
                )

            caps_raw = row.get("capabilities", "")
            caps = parse_capabilities(caps_raw) if caps_raw else frozenset({FOOD})
            gate_raw = row.get("cutoff") or row.get("gate") or ""

            eta_seconds = eta = gate = None
            if plan is not None:
                eta_seconds = float(plan.cumulative_seconds[i])
                eta = plan.start_time + dt.timedelta(seconds=eta_seconds)
                if gate_raw:
                    gate = parse_gate(gate_raw, plan.start_time, allow_bare=True)

            if gate_raw:
                caps = caps | frozenset({GATE})

            comment_parts = [c for c in (caps_raw, gate_raw) if c]
            stations.append(
                Station(
                    name=name,
                    lat=lat,
                    lon=lon,
                    kind="CSV",
                    capabilities=caps,
                    comment=", ".join(comment_parts),
                    index=i,
                    km=float(route.dist[i]) / 1000.0,
                    ele=float(route.ele[i]),
                    snap_error_m=snap_err,
                    gate=gate,
                    eta_seconds=eta_seconds,
                    eta=eta,
                )
            )

    return sorted(stations, key=lambda s: s.km)


@dataclass(frozen=True)
class Leg:
    """The course between two consecutive places offering some capability.

    A leg is what you have to carry across, which is why the fuelling plan is
    partitioned this way and not by the hour. Vertical is summed over an exact
    partition of the track's steps, so legs add up to the course totals.

    `start_station` is None on the opening leg and `end_station` on the closing
    one: the start line and the finish are boundaries too -- you leave the first
    carrying everything and reach the last with whatever is left.
    """

    index: int
    start_station: Station | None
    end_station: Station | None
    start_i: int
    end_i: int
    start_km: float
    end_km: float
    ascent: float
    descent: float
    start_seconds: float = 0.0
    end_seconds: float = 0.0
    start_clock: dt.datetime | None = None
    end_clock: dt.datetime | None = None
    dark_fraction: float = 0.0

    @property
    def start_name(self) -> str:
        return self.start_station.name if self.start_station else "START"

    @property
    def end_name(self) -> str:
        return self.end_station.name if self.end_station else "FINISH"

    @property
    def label(self) -> str:
        return f"{self.start_name} → {self.end_name}"

    @property
    def distance_km(self) -> float:
        return self.end_km - self.start_km

    @property
    def hours(self) -> float:
        return (self.end_seconds - self.start_seconds) / 3600.0

    @property
    def terrain(self) -> str:
        return terrain_label(self.ascent, self.descent)


def derive_legs(
    route: Route,
    stations: list[Station],
    capability: str = FOOD,
    plan: Plan | None = None,
    dark: list[tuple[dt.datetime, dt.datetime]] | None = None,
) -> list[Leg]:
    """Cut the course at every station offering `capability`.

    n boundary stations give n+1 legs, with a tail at each end. A capability no
    station offers -- or no stations at all -- gives one leg over the whole
    course, which is the right answer rather than a special case: you carry
    everything.

    Zero-length legs are dropped, so a station on the start line or the finish
    does not leave the fuel solver a leg with no hours in it to divide by.
    """
    last = len(route) - 1
    bounds: list[tuple[int, Station | None]] = [(0, None)]
    bounds += [(s.index, s) for s in stations if capability in s.capabilities]
    bounds.append((last, None))

    delta_ele = np.diff(route.ele)

    legs: list[Leg] = []
    start_i, start_station = bounds[0]
    for end_i, end_station in bounds[1:]:
        if end_i <= start_i:
            # A station coincident with the previous boundary. The later station
            # takes over that boundary's identity rather than opening a leg of
            # zero length.
            if end_station is not None:
                start_station = end_station
            continue

        steps = delta_ele[start_i:end_i]
        leg = Leg(
            index=len(legs) + 1,
            start_station=start_station,
            end_station=end_station,
            start_i=start_i,
            end_i=end_i,
            start_km=float(route.dist[start_i]) / 1000.0,
            end_km=float(route.dist[end_i]) / 1000.0,
            ascent=float(np.sum(steps.clip(min=0))),
            descent=float(-np.sum(steps.clip(max=0))),
        )

        if plan is not None:
            start_s = float(plan.cumulative_seconds[start_i])
            end_s = float(plan.cumulative_seconds[end_i])
            start_clock = plan.start_time + dt.timedelta(seconds=start_s)
            end_clock = plan.start_time + dt.timedelta(seconds=end_s)
            leg = replace(
                leg,
                start_seconds=start_s,
                end_seconds=end_s,
                start_clock=start_clock,
                end_clock=end_clock,
                dark_fraction=(
                    dark_fraction(start_clock, end_clock, dark) if dark else 0.0
                ),
            )

        legs.append(leg)
        start_i, start_station = end_i, end_station

    return legs
