"""Plotly figures for the pacing report.

Every figure is built for one `Palette`, so light and dark are two selected
renderings rather than an automatic flip. Colour is assigned by the job it
does: blue/orange for the two models (identity), a blue ramp for elevation
(magnitude), and a blue-to-red diverging scale through neutral gray for
climb-versus-descent (polarity). The fuel stack needs five identities at once
and takes the five categorical slots in fixed order; nothing here cycles a
palette.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .aidstations import Station
from .climbs import Climb
from .conditions import CourseWeather
from .gear import GearList
from .nutrition import FuelPlan
from .pacing import Plan
from .results import Field
from .route import Route
from .theme import FONT, Palette, base_layout, categorical, colorscale
from .thermal import KT_TO_KMH

#: Spacing for plotted geometry. Finer than the eye can resolve on screen at
#: this scale, and a fifth of the payload of the raw 3 m track.
PLOT_INTERVAL_M = 25.0

#: Spacing for the plan-view map. The loop's shape is fully described at this
#: resolution, and the map carries a colour array so its payload is the
#: report's largest.
MAP_INTERVAL_M = 50.0

#: Gradient band edges for the steepness histogram, as percentages.
GRADIENT_BANDS = (-100, -40, -25, -15, -5, 5, 15, 25, 40, 100)
 
#: Shown where the forecast has no value, in hover text.
_DASH = "\u2013"


def _lerp(a: str, b: str, t: float) -> str:
    """Blend two hex colours in sRGB."""
    ar, ag, ab = (int(a[i:i + 2], 16) for i in (1, 3, 5))
    br, bg, bb = (int(b[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % (
        round(ar + (br - ar) * t),
        round(ag + (bg - ag) * t),
        round(ab + (bb - ab) * t),
    )


def _is_dark(palette: Palette) -> bool:
    """True for the dark palette, by the luminance of its surface."""
    r, g, b = (int(palette.surface[i:i + 2], 16) for i in (1, 3, 5))
    return 0.299 * r + 0.587 * g + 0.114 * b < 128


def _midpoint(palette: Palette) -> str:
    """The diverging midpoint: neutral in hue, but dark enough to see.

    `palette.neutral` is a near-surface wash, meant to sit behind other marks.
    A bar painted with it disappears, so the midpoint used for marks is nudged
    towards the ink. Still grey; no hue introduced.
    """
    return _lerp(palette.neutral, palette.ink, 0.14)


def _diverging(
    palette: Palette, values: np.ndarray, floor: float = 0.25
) -> list[str]:
    """Map signed values onto the diverging scale, grey at zero.

    Magnitude is normalised against the largest absolute value present, so the
    midpoint sits at zero rather than at the middle of the data. `floor` lifts
    the smallest non-zero value clear of the midpoint; pass 0 when the series
    genuinely contains a zero that must read as neutral.
    """
    scale = float(np.max(np.abs(values))) or 1.0
    mid = _midpoint(palette)
    out = []
    for v in values:
        t = min(1.0, abs(float(v)) / scale)
        if t == 0.0:
            out.append(mid)
            continue
        pole = palette.climb if v > 0 else palette.descent
        out.append(_lerp(mid, pole, floor + (1.0 - floor) * t))
    return out


def km_at(plan: Plan, when: dt.datetime) -> float:
    """Planned distance in km at a wall-clock time."""
    elapsed = (when - plan.start_time).total_seconds()
    elapsed = float(np.clip(elapsed, 0.0, plan.total_seconds))
    return float(
        np.interp(elapsed, plan.cumulative_seconds, plan.route.dist)
    ) / 1000.0


def _hour_shapes(plan: Plan, palette: Palette) -> list[dict]:
    """Alternating hour bands plus a hairline at each boundary."""
    shapes = []
    for seg in plan.segments:
        if seg.index % 2 == 0:
            shapes.append(
                dict(
                    type="rect", xref="x", yref="paper",
                    x0=seg.start_km, x1=seg.end_km, y0=0, y1=1,
                    fillcolor=palette.band, line_width=0, layer="below",
                )
            )
        shapes.append(
            dict(
                type="line", xref="x", yref="paper",
                x0=seg.end_km, x1=seg.end_km, y0=0, y1=1,
                line=dict(color=palette.grid, width=1), layer="below",
            )
        )
    return shapes


def _night_shapes(
    plan: Plan, palette: Palette, dark: list[tuple[dt.datetime, dt.datetime]]
) -> tuple[list[dict], list[dict]]:
    """A strip along the top of the plot for the hours run in darkness."""
    shapes, notes = [], []
    for a, b in dark:
        x0, x1 = km_at(plan, a), km_at(plan, b)
        shapes.append(
            dict(
                type="rect", xref="x", yref="paper",
                x0=x0, x1=x1, y0=0.955, y1=1.0,
                fillcolor=palette.night, line_width=0, layer="below",
            )
        )
        notes.append(
            dict(
                x=(x0 + x1) / 2, y=0.9775, xref="x", yref="paper",
                text="dark " + a.strftime("%H:%M") + " to " + b.strftime("%H:%M"),
                showarrow=False,
                font=dict(family=FONT, size=10, color=palette.ink_secondary),
            )
        )
    return shapes, notes


def elevation_profile(
    plan: Plan,
    palette: Palette,
    dark: list[tuple[dt.datetime, dt.datetime]] | None = None,
    climbs: list[Climb] | None = None,
    stations: list[Station] | None = None,
    weather: CourseWeather | None = None,
) -> go.Figure:
    """The hero: the whole course, banded by hour, with darkness marked.

    `stations` is optional because a course file need not carry waypoints. When
    it does, each one is marked at the elevation of the track point it snapped
    to -- not at its own `<ele>`, which on the reference course is zero for all
    nine and would draw the aid stations at sea level.

    `weather` adds the forecast's freezing level as a dashed line in metres, on
    the axis the course already uses. Where the fill rises above it, the air is
    below zero and whatever falls, falls as snow.
    """
    route = plan.route
    profile = route.resample(PLOT_INTERVAL_M)
    km = np.round(profile.dist / 1000.0, 3)
    ele = np.round(profile.ele, 1)

    seg_ends = np.array([s.end_km for s in plan.segments])
    hour = np.clip(
        np.searchsorted(seg_ends, km, side="left") + 1, 1, len(plan.segments)
    )
    clock = [
        (plan.start_time + dt.timedelta(hours=float(h) - 1)).strftime("%a %H:%M")
        for h in hour
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=km, y=ele,
            mode="lines",
            line=dict(color=palette.series_1, width=2),
            fill="tozeroy",
            fillcolor=_lerp(
                palette.surface, palette.series_1,
                0.26 if _is_dark(palette) else 0.14,
            ),
            customdata=np.stack([hour.astype(object), clock], axis=-1),
            hovertemplate=(
                "<b>km %{x:.1f}</b>  %{y:.0f} m<br>"
                "hour %{customdata[0]}, from %{customdata[1]}<extra></extra>"
            ),
            name="Elevation",
        )
    )

    shapes = _hour_shapes(plan, palette)
    notes = [
        dict(
            x=(s.start_km + s.end_km) / 2, y=0.925, xref="x", yref="paper",
            text=str(s.index), showarrow=False,
            font=dict(family=FONT, size=10, color=palette.ink_muted),
        )
        for s in plan.segments
    ]

    if dark:
        night_shapes, night_notes = _night_shapes(plan, palette, dark)
        shapes += night_shapes
        notes += night_notes

    # Label the biggest climbs only; a label on every feature would be chaos.
    for climb in sorted(climbs or [], key=lambda c: -c.gain)[:4]:
        if not climb.is_climb:
            continue
        notes.append(
            dict(
                x=climb.end_km, y=climb.end_ele,
                text="+{:,.0f} m".format(climb.gain),
                showarrow=True, arrowhead=0, arrowwidth=1,
                arrowcolor=palette.axis, ax=0, ay=-22,
                font=dict(family=FONT, size=11, color=palette.ink),
            )
        )

    freezing = None
    if weather is not None and np.isfinite(weather.freezing_m).any():
        freezing = np.round(weather.freezing_m, 0)
        fig.add_trace(
            go.Scatter(
                x=np.round(weather.km, 3), y=freezing,
                mode="lines", name="0 \u00b0C level (forecast)",
                # Series 3 is the forecast's own, unadjusted numbers in both
                # weather figures; dashed so identity is not colour alone.
                line=dict(color=palette.series_3, width=1.5, dash="dash"),
                hovertemplate="0 \u00b0C level %{y:,.0f} m<extra></extra>",
            )
        )

    if stations:
        detail = []
        for st in stations:
            parts = []
            if st.eta is not None:
                parts.append("ETA " + st.eta.strftime("%a %H:%M"))
            if st.gate is not None:
                parts.append("gate " + st.gate.strftime("%a %H:%M"))
            caps = ", ".join(sorted(st.capabilities))
            if caps:
                parts.append(caps)
            detail.append("<br>".join(parts))

        fig.add_trace(
            go.Scatter(
                x=[round(st.km, 3) for st in stations],
                y=[round(st.ele, 1) for st in stations],
                mode="markers", name="Aid stations",
                # Ink, not a series hue: a station is an annotation on the
                # profile, not a second measurement of it. The surface ring is
                # what keeps a marker legible where it sits on the line.
                marker=dict(
                    symbol="circle", size=9, color=palette.ink,
                    line=dict(color=palette.surface, width=2),
                ),
                customdata=np.stack(
                    [
                        np.array([st.name for st in stations], dtype=object),
                        np.array(detail, dtype=object),
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>km %{x:.1f}, %{y:.0f} m"
                    "<br>%{customdata[1]}<extra></extra>"
                ),
            )
        )

    lo, hi = float(ele.min()), float(ele.max())
    if freezing is not None:
        lo = min(lo, float(np.nanmin(freezing)))
        hi = max(hi, float(np.nanmax(freezing)))

    legend = bool(stations) or freezing is not None
    layout = base_layout(palette, height=460)
    layout["margin"] = dict(l=56, r=24, t=40 if legend else 34, b=48)
    layout["showlegend"] = legend
    layout["shapes"] = shapes
    layout["annotations"] = notes
    layout["hovermode"] = "x"
    layout["xaxis"].update(
        title_text="Distance (km)", range=[0, float(km[-1])], showgrid=False
    )
    layout["yaxis"].update(title_text="Elevation (m)", range=[lo - 120, hi + 480])
    fig.update_layout(**layout)
    return fig


def _signed(value: float, places: int = 1) -> str:
    """A temperature with a true minus sign, as a figure's text wants it."""
    text = "{:.{}f}".format(abs(value), places)
    return ("−" if round(value, places) < 0 else "") + text


def feels_like(
    plan: Plan,
    course: CourseWeather,
    palette: Palette,
    dark: list[tuple[dt.datetime, dt.datetime]] | None = None,
) -> go.Figure:
    """How cold it will feel, where you are, when you get there.

    Three series on one temperature axis, in categorical order: feels-like,
    the air carried to the course's height, and the forecast at its own
    height, dotted like the Tobler ghost. The gap between the last two *is*
    the elevation adjustment, so when nothing was adjusted the forecast line
    is not drawn -- it would lie exactly under the air line. Where the
    forecast does not reach, the samples are NaN and the lines break.
    """
    km = np.round(course.km, 3)
    kt = course.wind_kmh / KT_TO_KMH
    gust = course.gust_kmh / KT_TO_KMH
    wind = [
        _DASH if not np.isfinite(w)
        else "{:.0f} ({:.0f}) kt {}".format(w, g, h)
        for w, g, h in zip(kt, gust, course.heading)
    ]
    cloud = [
        _DASH if c is None
        else "/".join(_DASH if x is None else str(x) for x in c)
        for c in course.cloud_pct
    ]
    clock = [
        (course.start_time + dt.timedelta(seconds=float(s))).strftime("%a %H:%M")
        for s in course.seconds
    ]
    detail = np.stack(
        [
            np.array(clock, dtype=object),
            np.array(["{:,.0f}".format(e) for e in course.ele], dtype=object),
            np.array(wind, dtype=object),
            np.array(cloud, dtype=object),
        ],
        axis=-1,
    )
    feels_hue, air_hue, forecast_hue = categorical(palette, 3)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=km, y=np.round(course.feels_c, 2), mode="lines",
            name="Feels like",
            line=dict(color=feels_hue, width=2.5),
            customdata=detail,
            hovertemplate=(
                "%{y:.1f} °C, %{customdata[0]}, %{customdata[1]} m"
                "<br>wind %{customdata[2]}, cloud %{customdata[3]}"
                "<extra>Feels like</extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=km, y=np.round(course.air_c, 2), mode="lines",
            name="Air where you are",
            line=dict(color=air_hue, width=2),
            hovertemplate="%{y:.1f} °C<extra>Air where you are</extra>",
        )
    )
    if course.adjusted:
        name = "Forecast at {:,.0f} m".format(course.forecast_ele_m)
        fig.add_trace(
            go.Scatter(
                x=km, y=np.round(course.forecast_c, 2), mode="lines",
                name=name,
                line=dict(color=forecast_hue, width=2, dash="dot"),
                hovertemplate="%{y:.1f} °C<extra>" + name + "</extra>",
            )
        )

    shapes = _hour_shapes(plan, palette)
    notes = []
    if dark:
        night_shapes, notes = _night_shapes(plan, palette, dark)
        shapes += night_shapes
    # Freezing is a reference, not a series: a hairline in the axis colour,
    # beneath the data.
    shapes.append(
        dict(
            type="line", xref="paper", x0=0, x1=1, yref="y", y0=0, y1=0,
            line=dict(color=palette.axis, width=1), layer="below",
        )
    )

    coldest = course.coldest
    if coldest is not None:
        notes.append(
            dict(
                x=round(coldest.km, 3), y=round(coldest.feels_c, 2),
                text="coldest " + _signed(coldest.feels_c) + " °C",
                showarrow=True, arrowhead=0, arrowwidth=1,
                arrowcolor=palette.axis, ax=0, ay=26,
                font=dict(family=FONT, size=11, color=palette.ink),
            )
        )

    plotted = [course.feels_c, course.air_c]
    if course.adjusted:
        plotted.append(course.forecast_c)
    values = np.concatenate(plotted)
    values = values[np.isfinite(values)]
    lo = min(float(values.min()), 0.0) if values.size else 0.0
    hi = max(float(values.max()), 0.0) if values.size else 0.0

    layout = base_layout(palette, height=400)
    layout["margin"] = dict(l=56, r=24, t=40, b=48)
    layout["showlegend"] = True
    layout["shapes"] = shapes
    layout["annotations"] = notes
    layout["hovermode"] = "x unified"
    layout["xaxis"].update(
        title_text="Distance (km)", range=[0, float(km[-1])], showgrid=False
    )
    layout["yaxis"].update(
        title_text="Temperature (°C)",
        range=[lo - 2.0, hi + 0.15 * (hi - lo) + 2.0],
    )
    fig.update_layout(**layout)
    return fig


def route_map(plan: Plan, palette: Palette) -> go.Figure:
    """The loop in plan view, coloured by elevation.

    Elevation is a magnitude, so it takes the sequential ramp. Colouring by
    hour segment was the original intent, but that would need 22 categorical
    hues; eight is the ceiling and cycling them is never allowed.
    """
    profile = plan.route.resample(MAP_INTERVAL_M)

    # Equirectangular projection about the course centroid, in kilometres, so
    # the loop keeps its true shape instead of being stretched by latitude.
    lat0 = float(np.mean(profile.lat))
    lon0 = float(np.mean(profile.lon))
    x = np.round((profile.lon - lon0) * np.cos(np.radians(lat0)) * 111.320, 4)
    y = np.round((profile.lat - lat0) * 110.540, 4)
    ele = np.round(profile.ele).astype(int)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x, y=y, mode="lines",
            line=dict(color=palette.axis, width=5),
            hoverinfo="skip", showlegend=False, name="track",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x, y=y, mode="markers",
            marker=dict(
                size=4, color=ele,
                colorscale=colorscale(palette), showscale=True,
                colorbar=dict(
                    title=dict(
                        text="Elevation (m)",
                        font=dict(color=palette.ink_secondary, size=11),
                    ),
                    tickfont=dict(color=palette.ink_muted, size=10),
                    outlinewidth=0, thickness=10, len=0.6, x=1.01,
                ),
            ),
            customdata=np.round(profile.dist / 1000.0, 2),
            hovertemplate=(
                "km %{customdata:.1f}, %{marker.color:.0f} m<extra></extra>"
            ),
            showlegend=False, name="elevation",
        )
    )

    # Hour boundaries, with a 2px surface ring so they sit above the track.
    hx, hy, labels = [], [], []
    for seg in plan.segments:
        j = int(np.argmin(np.abs(profile.dist - seg.end_km * 1000.0)))
        hx.append(float(x[j]))
        hy.append(float(y[j]))
        labels.append(
            "hour {} ends, km {:.1f}, {}".format(
                seg.index, seg.end_km, seg.end_clock.strftime("%a %H:%M")
            )
        )
    fig.add_trace(
        go.Scatter(
            x=hx, y=hy, mode="markers",
            marker=dict(
                size=9, color=palette.surface,
                line=dict(color=palette.ink, width=2),
            ),
            text=labels, hovertemplate="%{text}<extra></extra>",
            showlegend=False, name="hours",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[float(x[0])], y=[float(y[0])], mode="markers+text",
            marker=dict(
                size=13, color=palette.series_2,
                line=dict(color=palette.surface, width=2),
            ),
            text=["start / finish"], textposition="bottom center",
            textfont=dict(family=FONT, size=11, color=palette.ink),
            hovertemplate="Start and finish<extra></extra>",
            showlegend=False, name="start",
        )
    )

    layout = base_layout(palette, height=520)
    layout["margin"] = dict(l=40, r=90, t=16, b=44)
    layout["xaxis"].update(title_text="km east-west")
    layout["yaxis"].update(
        title_text="km north-south", scaleanchor="x", scaleratio=1
    )
    fig.update_layout(**layout)
    return fig


def ghost_line(plan: Plan, palette: Palette) -> go.Figure:
    """Jones-Ross against Tobler, both scaled to the same target.

    Both series are cumulative kilometres, so they share one axis honestly.
    Where they agree the plan is robust; where they part it is uncertain.
    """
    hours = np.array([s.end_seconds / 3600.0 for s in plan.segments])
    jr = np.array([s.end_km for s in plan.segments])
    tb = np.asarray(plan.tobler_km_at_hour)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([[0], hours]), y=np.concatenate([[0], tb]),
            mode="lines", name="Tobler (comparison)",
            line=dict(color=palette.series_2, width=2, dash="dot"),
            hovertemplate="hour %{x:.0f}, km %{y:.1f}<extra>Tobler</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([[0], hours]), y=np.concatenate([[0], jr]),
            mode="lines", name="Jones-Ross (the plan)",
            line=dict(color=palette.series_1, width=2),
            hovertemplate="hour %{x:.0f}, km %{y:.1f}<extra>Jones-Ross</extra>",
        )
    )

    gap = np.abs(jr - tb)
    k = int(np.argmax(gap))

    layout = base_layout(palette, height=380)
    layout["annotations"] = [
        dict(
            x=float(hours[k]), y=float((jr[k] + tb[k]) / 2),
            text="widest gap {:.1f} km".format(gap[k]),
            showarrow=True, arrowhead=0, arrowwidth=1,
            arrowcolor=palette.axis, ax=58, ay=0,
            font=dict(family=FONT, size=11, color=palette.ink),
        )
    ]
    layout["showlegend"] = True
    layout["hovermode"] = "x unified"
    layout["margin"] = dict(l=56, r=24, t=40, b=48)
    layout["xaxis"].update(
        title_text="Hours elapsed", dtick=2, range=[0, float(hours[-1])]
    )
    layout["yaxis"].update(title_text="Distance covered (km)", rangemode="tozero")
    fig.update_layout(**layout)
    return fig


def segment_strips(plan: Plan, palette: Palette, cols: int = 4) -> go.Figure:
    """One small multiple per hour, filled by whether the hour climbs or drops."""
    route = plan.route
    segs = plan.segments
    rows = -(-len(segs) // cols)

    titles = [
        "{} - {} - {:.1f} km".format(
            s.index, s.start_clock.strftime("%H:%M"), s.distance_km
        )
        for s in segs
    ]
    fig = make_subplots(
        rows=rows, cols=cols, subplot_titles=titles,
        vertical_spacing=0.06, horizontal_spacing=0.03,
    )

    net = np.array([s.net_ele for s in segs])
    fills = _diverging(palette, net)

    lo = float(route.ele.min()) - 60
    hi = float(route.ele.max()) + 60

    for n, (seg, fill) in enumerate(zip(segs, fills)):
        r, c = n // cols + 1, n % cols + 1
        i0, i1 = seg.i0, max(seg.i1, seg.i0 + 1)
        km = route.dist[i0:i1 + 1] / 1000.0
        ele = route.ele[i0:i1 + 1]
        # Thin the trace; sixty points draws an hour plainly at this size.
        if len(km) > 60:
            take = np.linspace(0, len(km) - 1, 60).astype(int)
            km, ele = km[take], ele[take]
        km, ele = np.round(km, 2), np.round(ele).astype(int)

        fig.add_trace(
            go.Scatter(
                x=km, y=ele, mode="lines",
                line=dict(color=fill, width=1.5),
                fill="tozeroy", fillcolor=_lerp(palette.surface, fill, 0.30),
                hovertemplate=(
                    "<b>Hour " + str(seg.index) + "</b>, " + seg.terrain
                    + "<br>km %{x:.1f}, %{y:.0f} m<extra></extra>"
                ),
                showlegend=False,
            ),
            row=r, col=c,
        )
        fig.update_xaxes(
            row=r, col=c, showgrid=False, showticklabels=False,
            linecolor=palette.axis, linewidth=1,
        )
        fig.update_yaxes(
            row=r, col=c, range=[lo, hi], showgrid=False, showticklabels=False,
            linecolor=palette.axis, linewidth=1,
        )

    layout = base_layout(palette, height=160 * rows)
    layout.pop("xaxis")
    layout.pop("yaxis")
    layout["margin"] = dict(l=16, r=16, t=34, b=16)
    fig.update_layout(**layout)
    for note in fig.layout.annotations:
        note.font = dict(family=FONT, size=11, color=palette.ink_secondary)
    return fig


def climb_inventory(
    climbs: list[Climb], plan: Plan, palette: Palette
) -> go.Figure:
    """Every major climb and descent as a signed bar: up is red, down is blue."""
    ordered = sorted(climbs, key=lambda c: c.start_km)
    if not ordered:
        fig = go.Figure()
        layout = base_layout(palette, height=160)
        layout["xaxis"].update(visible=False)
        layout["yaxis"].update(visible=False)
        fig.update_layout(**layout)
        fig.add_annotation(
            x=0.5, y=0.5, xref="paper", yref="paper",
            text="No sustained climbs or descents of 150 m or more",
            showarrow=False,
            font=dict(family=FONT, size=12, color=palette.ink_secondary),
        )
        return fig

    signed = np.array([c.gain if c.is_climb else -c.gain for c in ordered])
    labels = ["km {:.0f}-{:.0f}".format(c.start_km, c.end_km) for c in ordered]

    hours = []
    for c in ordered:
        touched = c.hours_touched(plan.segments)
        hours.append(
            "hour {}".format(touched[0]) if len(touched) == 1
            else "hours {}-{}".format(touched[0], touched[-1])
        )

    customdata = np.stack(
        [
            np.array([c.length_km for c in ordered], dtype=object),
            np.array([c.avg_gradient * 100 for c in ordered], dtype=object),
            np.array(hours, dtype=object),
        ],
        axis=-1,
    )

    fig = go.Figure(
        go.Bar(
            x=signed, y=list(range(len(ordered))), orientation="h",
            marker=dict(color=_diverging(palette, signed), line_width=0),
            customdata=customdata,
            hovertemplate=(
                "%{customdata[0]:.1f} km at %{customdata[1]:.1f} percent"
                "<br>%{customdata[2]}<extra></extra>"
            ),
            text=["{:,.0f} m".format(abs(v)) for v in signed],
            textposition="outside",
            textfont=dict(family=FONT, size=11, color=palette.ink_secondary),
            cliponaxis=False, showlegend=False,
        )
    )

    layout = base_layout(palette, height=34 * len(ordered) + 96)
    layout["margin"] = dict(l=100, r=40, t=16, b=48)
    layout["bargap"] = 0.34
    # One linear axis, so a metre is the same width either side of zero. The
    # range need not be symmetric; only the scale must be.
    left = float(-min(signed.min(), 0.0)) * 1.28
    right = float(max(signed.max(), 0.0)) * 1.18
    layout["xaxis"].update(
        title_text="descent (m)   <   0   >   climb (m)",
        range=[-left, right], zeroline=True,
        zerolinecolor=palette.axis, zerolinewidth=1,
    )
    layout["yaxis"].update(
        autorange="reversed", showgrid=False,
        tickmode="array", tickvals=list(range(len(ordered))), ticktext=labels,
        tickfont=dict(color=palette.ink_secondary, size=11),
    )
    fig.update_layout(**layout)
    return fig


def gradient_distribution(route: Route, palette: Palette) -> go.Figure:
    """How much of the course sits in each steepness band."""
    profile = route.resample(100.0)
    grad = profile.gradient[1:] * 100.0
    step = profile.step[1:]
    total = float(step.sum())

    edges = np.array(GRADIENT_BANDS, dtype=float)
    shares, labels = [], []
    for lo, hi in zip(edges, edges[1:]):
        mask = (grad >= lo) & (grad < hi)
        shares.append(float(step[mask].sum()) / total * 100.0)
        if lo <= -100:
            labels.append("below -40%")
        elif hi >= 100:
            labels.append("above +40%")
        else:
            labels.append("{:+.0f} to {:+.0f}%".format(lo, hi))

    shares = np.array(shares)

    # Colour by the band's rank either side of flat, not by its gradient. The
    # bands are equally spaced categories; scaling by gradient would wash out
    # the moderate ones and would leave the flat band off the midpoint.
    middle = (len(edges) - 2) // 2
    ranks = np.arange(len(shares), dtype=float) - middle

    fig = go.Figure(
        go.Bar(
            x=labels, y=shares,
            marker=dict(color=_diverging(palette, ranks, floor=0.0),
                        line_width=0),
            text=["{:.0f}%".format(s) if s >= 2 else "" for s in shares],
            textposition="outside",
            textfont=dict(family=FONT, size=11, color=palette.ink_secondary),
            customdata=shares * total / 100.0 / 1000.0,
            hovertemplate=(
                "%{y:.1f} percent of the course, %{customdata:.1f} km"
                "<extra></extra>"
            ),
            cliponaxis=False, showlegend=False,
        )
    )

    layout = base_layout(palette, height=380)
    layout["margin"] = dict(l=56, r=24, t=28, b=78)
    layout["xaxis"].update(
        title_text="Gradient band   (descending  <  flat  >  climbing)",
        showgrid=False, tickangle=-30,
        tickfont=dict(color=palette.ink_muted, size=10),
    )
    layout["yaxis"].update(
        title_text="Share of the course", rangemode="tozero", ticksuffix="%"
    )
    fig.update_layout(**layout)
    return fig


def _leg_ticks(fuel: FuelPlan) -> tuple[list[int], list[str]]:
    """Tick positions and labels for a per-leg axis.

    Numeric positions rather than a category axis, so a reference mark can be
    placed at a leg. The label names where the leg *ends*, because that is the
    aid station you are carrying this food to.
    """
    x = list(range(1, len(fuel.legs) + 1))
    labels = [
        "{} · {}".format(i, lf.leg.end_name) for i, lf in zip(x, fuel.legs)
    ]
    return x, labels


def fuel_stack(fuel: FuelPlan, palette: Palette) -> go.Figure:
    """Carbohydrate carried on each leg, stacked by product.

    One categorical hue per carbohydrate-bearing product, in the palette's fixed
    order, and a target mark per leg -- the two questions a fuelling plan has to
    answer are "does each leg add up?" and "what is it made of?", and a stack
    answers both without a second axis.

    A zero-carbohydrate product is absent rather than drawn flat at zero. That
    is also what keeps the shelf inside the five categorical slots: the caffeine
    tablet has no bar, so `categorical` is never asked for a sixth hue.

    In light mode three of the five hues fall below 3:1 against the surface.
    The validator reports that as a WARN requiring visible labels or a table
    view; the allocation table in the report is that table, and it writes down
    every number in the stack.
    """
    x, labels = _leg_ticks(fuel)
    products = fuel.carb_products
    hues = categorical(palette, len(products))

    fig = go.Figure()
    for product, hue in zip(products, hues):
        counts = fuel.counts_for(product)
        fig.add_trace(
            go.Bar(
                x=x, y=[n * product.carbs_g for n in counts],
                name=product.name,
                # 2 px of surface between segments, so a boundary is a gap
                # rather than two hues touching.
                marker=dict(
                    color=hue, line=dict(color=palette.surface, width=2)
                ),
                customdata=np.array(counts, dtype=object),
                hovertemplate=(
                    "%{customdata} × " + product.name
                    + "<br>%{y:.0f} g carbohydrate<extra></extra>"
                ),
            )
        )

    # The target is a mark, not a line across the chart: it differs per leg,
    # and a continuous line would imply the legs are a time series.
    fig.add_trace(
        go.Scatter(
            x=x, y=[round(lf.target_carbs, 1) for lf in fuel.legs],
            mode="markers", name="Leg target",
            marker=dict(
                symbol="line-ew", size=32,
                line=dict(color=palette.ink, width=2),
            ),
            hovertemplate="target %{y:.0f} g<extra></extra>",
        )
    )

    layout = base_layout(palette, height=440)
    layout["barmode"] = "stack"
    layout["bargap"] = 0.34
    layout["showlegend"] = True
    layout["margin"] = dict(l=56, r=24, t=56, b=96)
    layout["xaxis"].update(
        title_text="Leg, and the station it ends at",
        showgrid=False, tickangle=-30,
        tickmode="array", tickvals=x, ticktext=labels,
        tickfont=dict(color=palette.ink_muted, size=10),
    )
    layout["yaxis"].update(
        title_text="Carbohydrate carried (g)", rangemode="tozero"
    )
    fig.update_layout(**layout)
    return fig


def sodium_rate(fuel: FuelPlan, palette: Palette) -> go.Figure:
    """Sodium intake rate per leg, against the guidance band.

    A separate figure rather than a second axis on the stack: grams of
    carbohydrate and milligrams per hour share no scale, and putting them in
    one frame would invite a comparison of heights that means nothing.

    Every bar takes the same hue. The legs are all the same kind of thing, so
    recolouring the ones outside the band would be colour by value on a
    categorical entity; the band does that work by being drawn, and the
    outliers say "low" or "high" in words.
    """
    x, labels = _leg_ticks(fuel)
    rates = [lf.sodium_mg_per_hour for lf in fuel.legs]
    flags = [lf.sodium_flag(fuel.targets.sodium_band) for lf in fuel.legs]
    low, high = fuel.targets.sodium_band

    fig = go.Figure(
        go.Bar(
            x=x, y=[round(r, 1) for r in rates],
            marker=dict(
                color=palette.series_1,
                line=dict(color=palette.surface, width=2),
            ),
            text=flags,
            textposition="outside",
            textfont=dict(family=FONT, size=11, color=palette.ink_secondary),
            customdata=np.stack(
                [
                    np.array([lf.sodium_mg for lf in fuel.legs], dtype=object),
                    np.array(
                        [lf.leg.hours for lf in fuel.legs], dtype=object
                    ),
                ],
                axis=-1,
            ),
            hovertemplate=(
                "%{y:.0f} mg per hour<br>"
                "%{customdata[0]:.0f} mg over %{customdata[1]:.1f} h"
                "<extra></extra>"
            ),
            cliponaxis=False, showlegend=False,
        )
    )

    layout = base_layout(palette, height=400)
    layout["bargap"] = 0.34
    layout["margin"] = dict(l=56, r=24, t=28, b=96)
    layout["shapes"] = [
        dict(
            type="rect", xref="paper", yref="y",
            x0=0, x1=1, y0=low, y1=high,
            fillcolor=_lerp(palette.surface, palette.ink, 0.07),
            line_width=0, layer="below",
        )
    ]
    layout["annotations"] = [
        dict(
            xref="paper", yref="y", x=1, y=high,
            xanchor="right", yanchor="bottom",
            text="guidance band {:.0f}–{:.0f} mg/h".format(low, high),
            showarrow=False,
            font=dict(family=FONT, size=10, color=palette.ink_muted),
        )
    ]
    layout["xaxis"].update(
        title_text="Leg, and the station it ends at",
        showgrid=False, tickangle=-30,
        tickmode="array", tickvals=x, ticktext=labels,
        tickfont=dict(color=palette.ink_muted, size=10),
    )
    layout["yaxis"].update(
        title_text="Sodium (mg per hour)", rangemode="tozero"
    )
    fig.update_layout(**layout)
    return fig


def pack_weight(
    fuel: FuelPlan, gear: GearList | None, palette: Palette
) -> go.Figure:
    """What is on your back, kilometre by kilometre.

    One series, so no legend: the title names it and a key to one thing is
    noise. The line only ever falls -- with no drop bags nothing is added after
    the start line -- and it lands on the gear weight, because the plan carries
    exactly what it eats.

    The axis starts at zero. Truncating it would exaggerate the decline, and the
    interesting fact about this shape is the *proportion* of the load that is
    food. The horizontal line is the gear, which explains why the fall stops
    where it does instead of leaving the reader to guess.

    Fluid is absent on purpose. Eight refill points mean no race-scale volume is
    ever carried, and a litre folded in would inflate a number meant to be
    quotable.
    """
    floor = gear.pack_g if gear is not None else 0.0
    left = fuel.total_weight_g

    km = [fuel.legs[0].leg.start_km]
    grams = [floor + left]
    names = ["Start line"]
    for lf in fuel.legs:
        left -= lf.weight_g
        km.append(lf.leg.end_km)
        grams.append(floor + left)
        names.append(lf.leg.end_name)

    fig = go.Figure(
        go.Scatter(
            x=[round(v, 2) for v in km],
            y=[round(v, 1) for v in grams],
            mode="lines+markers",
            line=dict(color=palette.series_1, width=2, shape="hv"),
            marker=dict(size=8, color=palette.series_1,
                        line=dict(color=palette.surface, width=2)),
            fill="tozeroy",
            fillcolor=_lerp(
                palette.surface, palette.series_1,
                0.26 if _is_dark(palette) else 0.14,
            ),
            customdata=names,
            hovertemplate=(
                "<b>km %{x:.1f}</b>, %{customdata}<br>"
                "%{y:,.0f} g on your back<extra></extra>"
            ),
            showlegend=False,
        )
    )

    layout = base_layout(palette, height=360)
    layout["margin"] = dict(l=64, r=24, t=20, b=52)
    layout["shapes"] = [
        dict(
            type="line", xref="paper", yref="y",
            x0=0, x1=1, y0=floor, y1=floor,
            line=dict(color=palette.ink_muted, width=1, dash="dot"),
            layer="above",
        )
    ]
    layout["annotations"] = [
        dict(
            xref="paper", yref="y", x=0, y=floor,
            xanchor="left", yanchor="bottom",
            text="gear: {:,.0f} g, never eaten".format(floor),
            showarrow=False,
            font=dict(family=FONT, size=10, color=palette.ink_muted),
        )
    ]
    layout["xaxis"].update(title_text="Distance (km)", rangemode="tozero")
    layout["yaxis"].update(title_text="On your back (g)", rangemode="tozero")
    fig.update_layout(**layout)
    return fig


def field_position(
    field: Field, target_hours: float, palette: Palette, bin_minutes: int = 30
) -> go.Figure:
    """Where a target time would have landed in one edition's finish times."""
    hours = field.hours
    width = bin_minutes / 60.0
    lo = np.floor(hours.min() / width) * width
    hi = np.ceil(hours.max() / width) * width + width
    counts, edges = np.histogram(hours, bins=np.arange(lo, hi + width, width))
    centres = (edges[:-1] + edges[1:]) / 2.0

    # Emphasis, not a second series: bins the target does not beat stay muted.
    colours = [
        palette.series_1 if c < target_hours
        else _lerp(palette.surface, palette.series_1, 0.34)
        for c in centres
    ]

    fig = go.Figure(
        go.Bar(
            x=centres, y=counts, width=width * 0.92,
            marker=dict(color=colours, line_width=0),
            hovertemplate=(
                "%{y} finishers near %{x:.1f} h<extra></extra>"
            ),
            showlegend=False,
        )
    )

    place = field.placing_for(target_hours)
    pct = field.percentile_for(target_hours)
    top = float(counts.max())
    fig.add_shape(
        type="line", x0=target_hours, x1=target_hours, y0=0, y1=top * 1.14,
        line=dict(color=palette.series_2, width=2),
    )

    layout = base_layout(palette, height=360)
    layout["margin"] = dict(l=56, r=24, t=46, b=48)
    layout["annotations"] = [
        dict(
            x=target_hours, y=top * 1.14, xanchor="left", yanchor="bottom",
            text="<b>{:.0f} h</b> would place {} of {}, ahead of {:.0f}%".format(
                target_hours, place, len(field), pct
            ),
            showarrow=False, xshift=6,
            font=dict(family=FONT, size=12, color=palette.ink),
        )
    ]
    layout["xaxis"].update(
        title_text="Finish time (hours)", dtick=2, showgrid=False
    )
    layout["yaxis"].update(title_text="Finishers", rangemode="tozero")
    fig.update_layout(**layout)
    return fig
