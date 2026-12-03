"""Palette and chart chrome.

Values come from the validated reference palette. Both modes are *selected*:
the dark column is the same hues re-stepped for the dark surface, not an
automatic flip of the light one. Every pair used here was run through the
palette validator and passes all six checks in both modes.

Slots in use:
    series 1 (blue)    Jones-Ross, the primary model
    series 2 (orange)  Tobler, the comparison ghost
    series 3 (aqua)    third product in the fuel stack
    series 4 (yellow)  fourth product
    series 5 (magenta) fifth product
    diverging          blue <-> red for climb/descent polarity, gray midpoint
    sequential         blue ramp for elevation magnitude

Series 3 to 5 exist because a stacked bar of five products needs five hues and
cycling is forbidden. All five were validated together as one categorical
palette, not added one at a time: the checks that matter are about adjacent
*pairs*, so a hue is only safe in the company it keeps. In light mode the three
new slots are below 3:1 against the surface, which the validator reports as a
WARN and which is discharged by the allocation table -- every number in the
stack is also written down.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Palette:
    """One mode's worth of colour.

    Attributes:
        surface: Chart surface.
        plane: Page background behind the cards.
        ink, ink_secondary, ink_muted: Text, in descending prominence.
        grid, axis: Hairline chrome.
        series_1 ... series_5: Categorical slots, assigned in order
            and never cycled. Use `categorical()` rather than reading them
            positionally.
        climb, descent, neutral: Diverging poles and midpoint.
        night: Wash for hours run in darkness.
        border: Hairline ring.
    """

    surface: str
    plane: str
    ink: str
    ink_secondary: str
    ink_muted: str
    grid: str
    axis: str
    series_1: str
    series_2: str
    series_3: str
    series_4: str
    series_5: str
    climb: str
    descent: str
    neutral: str
    night: str
    border: str
    band: str
    sequential: tuple[str, ...]


#: Blue ramp, light -> dark. Sequential encoding of elevation.
_BLUE_RAMP = (
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
    "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
    "#184f95", "#104281", "#0d366b",
)

LIGHT = Palette(
    surface="#fcfcfb",
    plane="#f9f9f7",
    ink="#0b0b0b",
    ink_secondary="#52514e",
    ink_muted="#898781",
    grid="#e1e0d9",
    axis="#c3c2b7",
    series_1="#2a78d6",
    series_2="#eb6834",
    series_3="#1baf7a",
    series_4="#eda100",
    series_5="#e87ba4",
    climb="#e34948",
    descent="#2a78d6",
    neutral="#f0efec",
    night="#dcdcd6",
    border="rgba(11,11,11,0.10)",
    band="rgba(11,11,11,0.025)",
    sequential=_BLUE_RAMP,
)

DARK = Palette(
    surface="#1a1a19",
    plane="#0d0d0d",
    ink="#ffffff",
    ink_secondary="#c3c2b7",
    ink_muted="#898781",
    grid="#2c2c2a",
    axis="#383835",
    series_1="#3987e5",
    series_2="#d95926",
    series_3="#199e70",
    series_4="#c98500",
    series_5="#d55181",
    climb="#e66767",
    descent="#3987e5",
    neutral="#383835",
    night="#242422",
    border="rgba(255,255,255,0.10)",
    band="rgba(255,255,255,0.03)",
    sequential=_BLUE_RAMP,
)

#: Categorical slots in assignment order.
_CATEGORICAL = ("series_1", "series_2", "series_3", "series_4", "series_5")


def categorical(palette: Palette, n: int | None = None) -> tuple[str, ...]:
    """The first `n` categorical hues, in fixed assignment order.

    Raises rather than wrapping. Reusing series 1 for a sixth entity would say
    two different things are the same thing, and it is the caller who knows
    whether the right fix is an "other" bucket or a facet -- so the caller is
    told, loudly, instead of being handed a chart that reads as a lie.
    """
    slots = tuple(getattr(palette, name) for name in _CATEGORICAL)
    if n is None:
        return slots
    if not 0 <= n <= len(slots):
        raise ValueError(
            f"{n} categorical series requested but the palette has "
            f"{len(slots)}; cycling is not an option. Group the tail into "
            f"one series or facet the chart."
        )
    return slots[:n]


#: The system sans. No display or serif face anywhere, including hero figures.
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def colorscale(palette: Palette) -> list[list]:
    """The sequential ramp as a Plotly colorscale."""
    n = len(palette.sequential) - 1
    return [[i / n, c] for i, c in enumerate(palette.sequential)]


def base_layout(palette: Palette, height: int = 420) -> dict:
    """Chart chrome shared by every figure: recessive grid, hairline axes."""
    axis = dict(
        showgrid=True,
        gridcolor=palette.grid,
        gridwidth=1,
        zeroline=False,
        linecolor=palette.axis,
        linewidth=1,
        tickfont=dict(color=palette.ink_muted, size=11),
        title=dict(font=dict(color=palette.ink_secondary, size=12)),
        automargin=True,
    )
    return dict(
        height=height,
        paper_bgcolor=palette.surface,
        plot_bgcolor=palette.surface,
        font=dict(family=FONT, color=palette.ink_secondary, size=12),
        margin=dict(l=56, r=24, t=16, b=48),
        xaxis=dict(axis),
        yaxis=dict(axis),
        hoverlabel=dict(
            bgcolor=palette.surface,
            bordercolor=palette.border,
            font=dict(family=FONT, size=12, color=palette.ink),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom", y=1.0,
            xanchor="left", x=0,
            font=dict(color=palette.ink_secondary, size=12),
            bgcolor="rgba(0,0,0,0)",
        ),
        showlegend=False,
    )
