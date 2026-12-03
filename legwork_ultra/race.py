"""Race configuration loaded from `race.toml`.

A `race.toml` file holds the facts about one race -- its name, GPX path,
start clock, target duration, UTC offset, advertised totals, and any past
edition results -- so the engine stays race-agnostic and the runner does not
have to pass ten flags on every build.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .results import Edition

_TOP_KEYS = frozenset({
    "name",
    "gpx",
    "start",
    "hours",
    "tz",
    "fatigue",
    "out",
    "advertised_km",
    "advertised_ascent_m",
    "stations",
    "nutrition",
    "gear",
    "weather",
    "crosscheck",
    "forecast_ele",
    "lapse_rate",
    "editions",
})

_EDITION_KEYS = frozenset({
    "year",
    "file",
    "course_km",
    "full_course",
    "note",
    "columns",
})


@dataclass(frozen=True)
class RaceConfig:
    """Declarative settings for a single race, typically read from `race.toml`."""

    name: str | None = None
    gpx: Path | None = None
    start: str | None = None
    hours: float | None = None
    tz: float | None = None
    fatigue: float | None = None
    out: Path | None = None
    advertised_km: float | None = None
    advertised_ascent_m: float | None = None
    stations: Path | None = None
    nutrition: Path | None = None
    gear: Path | None = None
    weather: Path | None = None
    crosscheck: Path | None = None
    forecast_ele: float | None = None
    lapse_rate: float | None = None
    editions: tuple[Edition, ...] = ()


def _resolve(base: Path, raw: Any, key: str) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{key} must be a non-empty path string")
    p = Path(raw)
    return p if p.is_absolute() else (base / p)


def _opt_float(raw: Any, key: str) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{key} must be a number")
    return float(raw)


def _opt_str(raw: Any, key: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"{key} must be a string")
    return raw


def _parse_edition(raw: Any, base: Path, idx: int) -> Edition:
    if not isinstance(raw, dict):
        raise ValueError(f"editions[{idx}] must be a table")
    unknown = sorted(set(raw) - _EDITION_KEYS)
    if unknown:
        raise ValueError(
            f"editions[{idx}] has unknown key(s): {', '.join(unknown)}"
        )
    if "year" not in raw or isinstance(raw["year"], bool) or not isinstance(raw["year"], int):
        raise ValueError(f"editions[{idx}].year must be an integer")
    if "file" not in raw or not isinstance(raw["file"], str) or not raw["file"].strip():
        raise ValueError(f"editions[{idx}].file must be a non-empty path string")

    file_path = Path(raw["file"])
    resolved_file = str(file_path if file_path.is_absolute() else (base / file_path))

    course_km = _opt_float(raw.get("course_km", 0.0), f"editions[{idx}].course_km")
    full_course = raw.get("full_course", True)
    if not isinstance(full_course, bool):
        raise ValueError(f"editions[{idx}].full_course must be a boolean")
    note = _opt_str(raw.get("note", ""), f"editions[{idx}].note") or ""

    columns = raw.get("columns")
    if columns is not None:
        if not isinstance(columns, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in columns.items()
        ):
            raise ValueError(f"editions[{idx}].columns must map field names to column names")
        columns = dict(columns)

    return Edition(
        year=raw["year"],
        filename=resolved_file,
        course_km=course_km if course_km is not None else 0.0,
        full_course=full_course,
        note=note,
        columns=columns,
    )


def load_race_config(path: str | Path) -> RaceConfig:
    """Parse a `race.toml` file and resolve relative paths against its folder."""
    p = Path(path)
    base = p.resolve().parent
    try:
        data = tomllib.loads(p.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as err:
        raise ValueError(f"{p}: invalid TOML ({err})") from err

    unknown = sorted(set(data) - _TOP_KEYS)
    if unknown:
        raise ValueError(f"{p}: unknown key(s): {', '.join(unknown)}")

    raw_editions = data.get("editions", [])
    if not isinstance(raw_editions, list):
        raise ValueError(f"{p}: editions must be an array of tables ([[editions]])")
    editions = tuple(
        _parse_edition(item, base, i) for i, item in enumerate(raw_editions)
    )

    return RaceConfig(
        name=_opt_str(data.get("name"), "name"),
        gpx=_resolve(base, data.get("gpx"), "gpx"),
        start=_opt_str(data.get("start"), "start"),
        hours=_opt_float(data.get("hours"), "hours"),
        tz=_opt_float(data.get("tz"), "tz"),
        fatigue=_opt_float(data.get("fatigue"), "fatigue"),
        out=_resolve(base, data.get("out"), "out"),
        advertised_km=_opt_float(data.get("advertised_km"), "advertised_km"),
        advertised_ascent_m=_opt_float(
            data.get("advertised_ascent_m"), "advertised_ascent_m"
        ),
        stations=_resolve(base, data.get("stations"), "stations"),
        nutrition=_resolve(base, data.get("nutrition"), "nutrition"),
        gear=_resolve(base, data.get("gear"), "gear"),
        weather=_resolve(base, data.get("weather"), "weather"),
        crosscheck=_resolve(base, data.get("crosscheck"), "crosscheck"),
        forecast_ele=_opt_float(data.get("forecast_ele"), "forecast_ele"),
        lapse_rate=_opt_float(data.get("lapse_rate"), "lapse_rate"),
        editions=editions,
    )
