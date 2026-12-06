"""Historical race results: who finished, and how long it took.

Used to place a target time in the context of the real field. Cannot be used
to validate pacing *within* the race -- results CSVs typically carry finish
times only, with no checkpoint splits.

Editions are supplied explicitly (for instance from `race.toml`) so the engine
never hardcodes any particular race's files or short-course history.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

#: Common column name variants across timing systems and languages.
_PLACE = ("Pl", "Pl.", "Place", "Pos", "Pos.", "Rank", "Overall", "place")
_BIB = ("Pet", "Pet.", "Bib", "No", "No.", "Number", "bib")
_NAME = ("Name", "Runner", "Athlete", "Full Name", "name")
_BIRTH = ("Anno", "Anno.", "YOB", "Birth Year", "Year", "birth_year")
_TIME = (
    "Tempo",
    "Time",
    "Finish",
    "Finish Time",
    "Chip Time",
    "Gun Time",
    "Net Time",
    "time",
    "hours",
)


@dataclass(frozen=True)
class Edition:
    """One running of a race, and what its results can be compared against.

    Attributes:
        year: Race year.
        filename: Results CSV path (relative to the results directory or absolute).
        course_km: Distance actually run that year, not necessarily the advertised one.
        full_course: True when the year ran the full route. Only full editions
            are comparable with a full-course target.
        note: Explanation for the report, especially when `full_course` is False.
        columns: Optional mapping from canonical fields (``time``, ``place``,
            ``bib``, ``name``, ``birth_year``) to exact CSV column headers.
    """

    year: int
    filename: str
    course_km: float = 0.0
    full_course: bool = True
    note: str = ""
    columns: dict[str, str] | None = None


def _find_column(
    df: pd.DataFrame,
    names: tuple[str, ...],
    explicit: str | None = None,
) -> str | None:
    if explicit is not None:
        if explicit not in df.columns:
            raise KeyError(f"mapped column {explicit!r} not in {list(df.columns)}")
        return explicit
    lower_map = {c.casefold(): c for c in df.columns}
    for n in names:
        if n in df.columns:
            return n
        hit = lower_map.get(n.casefold())
        if hit is not None:
            return hit
    return None


def _parse_time(series: pd.Series, *, as_hours: bool = False) -> pd.Series:
    """HH:MM:SS (or HH:MM, or numeric hours) to seconds.

    Anything that is not a valid time -- a DNF or DSQ marker, a blank -- becomes
    NaN so the caller can drop the row.
    """
    if as_hours:
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().any():
            return numeric * 3600.0

    text = series.astype(str).str.strip()
    parts = text.str.split(":", expand=True)
    if parts.shape[1] == 2:
        numeric = parts.apply(pd.to_numeric, errors="coerce")
        return numeric[0] * 3600.0 + numeric[1] * 60.0
    if parts.shape[1] >= 3:
        parts = parts.iloc[:, :3]
        numeric = parts.apply(pd.to_numeric, errors="coerce")
        return numeric[0] * 3600.0 + numeric[1] * 60.0 + numeric[2]

    # Fallback: plain numeric hours if no colons appeared.
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric * 3600.0


@dataclass(frozen=True)
class Field:
    """One edition's finishers.

    Attributes:
        edition: Which running of the race, and whether it is comparable.
        finishers: place, bib, name, birth_year, seconds, hours.
    """

    edition: Edition
    finishers: pd.DataFrame

    def __len__(self) -> int:
        return len(self.finishers)

    @property
    def year(self) -> int:
        return self.edition.year

    @property
    def comparable(self) -> bool:
        """True when this field can be compared with a full-course target."""
        return self.edition.full_course

    @property
    def hours(self) -> np.ndarray:
        return self.finishers["hours"].to_numpy()

    @property
    def winning_hours(self) -> float:
        return float(self.hours.min())

    @property
    def median_hours(self) -> float:
        return float(np.median(self.hours))

    @property
    def slowest_hours(self) -> float:
        return float(self.hours.max())

    def placing_for(self, target_hours: float) -> int:
        """Finishing position a given time would have taken in this edition."""
        return int(np.sum(self.hours < target_hours)) + 1

    def percentile_for(self, target_hours: float) -> float:
        """Percentage of this field a given time would have beaten."""
        return float(np.mean(self.hours > target_hours) * 100.0)


def load_field(path: str | Path, edition: Edition) -> Field:
    """Load one results CSV into the canonical `Field` table."""
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]
    mapping = edition.columns or {}

    time_col = _find_column(df, _TIME, mapping.get("time"))
    if time_col is None:
        raise KeyError(f"none of {_TIME} in {list(df.columns)}")

    place_col = _find_column(df, _PLACE, mapping.get("place"))
    bib_col = _find_column(df, _BIB, mapping.get("bib"))
    name_col = _find_column(df, _NAME, mapping.get("name"))
    birth_col = _find_column(df, _BIRTH, mapping.get("birth_year"))

    seconds = _parse_time(
        df[time_col], as_hours=(time_col.casefold() == "hours")
    )
    n = len(df)
    out = pd.DataFrame(
        {
            "place": (
                pd.to_numeric(df[place_col], errors="coerce")
                if place_col is not None
                else pd.Series(np.nan, index=df.index)
            ),
            "bib": (
                pd.to_numeric(df[bib_col], errors="coerce")
                if bib_col is not None
                else pd.Series(np.nan, index=df.index)
            ),
            "name": (
                df[name_col].astype(str).str.strip()
                if name_col is not None
                else pd.Series([""] * n, index=df.index)
            ),
            "birth_year": (
                pd.to_numeric(df[birth_col], errors="coerce")
                if birth_col is not None
                else pd.Series(np.nan, index=df.index)
            ),
            "seconds": seconds,
        }
    ).dropna(subset=["seconds"])

    out["hours"] = out["seconds"] / 3600.0
    out = out.reset_index(drop=True)
    if place_col is None and len(out):
        out["place"] = out["seconds"].rank(method="min").astype(float)
    return Field(edition=edition, finishers=out)


def load_all_fields(
    directory: str | Path = ".",
    editions: Sequence[Edition] = (),
) -> dict[int, Field]:
    """Load every configured edition present on disk, keyed by year."""
    directory = Path(directory)
    fields: dict[int, Field] = {}
    for edition in editions:
        raw_path = Path(edition.filename)
        path = raw_path if raw_path.is_absolute() else (directory / raw_path)
        if path.exists():
            try:
                fields[edition.year] = load_field(path, edition)
            except (ValueError, KeyError) as err:
                # Neither pandas nor a missing column names the file.
                reason = err.args[0] if err.args else err
                raise ValueError("{}: {}".format(path, reason)) from err
    return fields


def comparable_fields(fields: dict[int, Field]) -> dict[int, Field]:
    """Only the editions run on the full course."""
    return {y: f for y, f in fields.items() if f.comparable}
