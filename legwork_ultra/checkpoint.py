"""The dial positions, as a file.

This closes the loop the sliders open. Drag them in the browser, press Save, and
a two-column CSV lands in your downloads; hand it back with `--checkpoint` and
the next build starts where you left off, with the shopping list to match.

The format is deliberately the dullest thing that works: `setting,value`, one per
line, which the runner can read, diff, keep in the repo or edit in a spreadsheet.
It is not JSON because nobody edits JSON by hand on a phone.

The leg goes in the key. Undotted is the master, `station_carbs_g.3` is leg 3,
and `nudge.7.PH Electrolyte Capsule` is a delta on one product on one leg. For
drink mix the two mean different things and the file says so by position
alone: the undotted row is a ceiling on every leg you have not set, a dotted
row is the count on that leg. Every file written before per-leg settings
existed is still valid, unchanged.

Every error is hard and names the file and the line. An unrecognised setting
stops the run, and so does a gear name, a leg or a product that matches
nothing. Each could have been a warning; each would then be silent, and a
misspelt setting that quietly changes nothing is the expensive kind of bug --
you find it in a shop.

Knows the dials, the per-leg rows and `exclude_gear`. Nothing about races: the
legs and the shelf are checked by `leg_overrides`, which is handed both.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from .aidstations import Leg
from .nutrition import LegOverride, Product

#: Settings that appear at most once, and what they parse as.
SCALARS: dict[str, type] = {
    "station_carbs_g": float,
    "drink_mix_per_leg": int,
    "fluid_ml_per_hour": float,
}

#: Settings that may repeat.
LISTS = ("exclude_gear",)

#: Settings that may also be set on one leg, as `<setting>.<leg>`. Fluid is not
#: among them: it moves no food, so a per-leg rate would be nine controls that
#: change one derived number.
PER_LEG = ("station_carbs_g", "drink_mix_per_leg")

#: The per-leg, per-product delta: `nudge.<leg>.<product>`.
NUDGE = "nudge"

_HEADER = ("setting", "value")


@dataclass(frozen=True)
class LegSetting:
    """One per-leg row, as the file wrote it.

    Checked against the course and the shelf by `leg_overrides`, not here,
    because the file alone knows neither. `line` is kept so that check can still
    name the line; it takes no part in equality, so a round-trip compares what
    was set and not where.
    """

    leg: int
    setting: str
    value: float | int
    product: str | None = None
    line: int = field(default=0, compare=False)

    @property
    def key(self) -> str:
        """The first column, as `dumps` writes it."""
        if self.setting == NUDGE:
            return "{}.{}.{}".format(NUDGE, self.leg, self.product)
        return "{}.{}".format(self.setting, self.leg)


@dataclass(frozen=True)
class Checkpoint:
    """A saved dial position. `None` means the file was silent about it, which is
    what lets a built-in default sit underneath."""

    station_carbs_g: float | None = None
    drink_mix_per_leg: int | None = None
    fluid_ml_per_hour: float | None = None
    exclude_gear: tuple[str, ...] = ()
    legs: tuple[LegSetting, ...] = ()
    #: The file name, so an error raised after loading can still name it.
    source: str = field(default="checkpoint", compare=False)

    @property
    def dials(self) -> dict[str, float | int]:
        """Only the master dials the file actually named."""
        return {
            name: getattr(self, name)
            for name in SCALARS
            if getattr(self, name) is not None
        }


def load_checkpoint(path: str | Path) -> Checkpoint:
    """Read a saved dial position.

    Raises:
        ValueError: If a setting is unrecognised, a setting appears twice, a row
            has no value, or a value will not parse. Every message names the file
            and the line.
    """
    path = Path(path)
    scalars: dict[str, float | int] = {}
    excluded: list[str] = []
    legs: list[LegSetting] = []
    seen: set[str] = set()

    with path.open(newline="", encoding="utf-8-sig") as handle:
        for n, row in enumerate(csv.reader(handle), start=1):
            if not row or not row[0].strip():
                continue
            key = row[0].strip()
            if n == 1 and tuple(c.strip() for c in row[:2]) == _HEADER:
                continue
            where = "{} line {}".format(path.name, n)
            if len(row) < 2 or not row[1].strip():
                raise ValueError(f"{where}: {key!r} has no value")
            value = row[1].strip()

            if key in LISTS:
                excluded.append(value)
                continue
            if "." in key:
                if key in seen:
                    raise ValueError(f"{where}: {key!r} is set twice")
                seen.add(key)
                legs.append(_leg_setting(key, value, where, n))
                continue
            if key not in SCALARS:
                raise ValueError(_not_a_setting(key, where))
            if key in scalars:
                raise ValueError(f"{where}: {key!r} is set twice")
            scalars[key] = _parse(SCALARS[key], key, value, where)

    return Checkpoint(exclude_gear=tuple(excluded), legs=tuple(legs),
                      source=path.name, **scalars)


def _not_a_setting(key: str, where: str) -> str:
    expected = sorted(SCALARS) + list(LISTS) + [
        "{}.<leg>".format(s) for s in PER_LEG
    ] + ["{}.<leg>.<product>".format(NUDGE)]
    return f"{where}: {key!r} is not a setting; expected one of " + ", ".join(
        expected)


def _parse(kind: type, key: str, value: str, where: str) -> float | int:
    try:
        return kind(value)
    except ValueError:
        raise ValueError(
            f"{where}: {key} value {value!r} is not a number"
        ) from None


def _leg_setting(key: str, value: str, where: str, line: int) -> LegSetting:
    """Parse a dotted key. The shape is checked here; the leg and the product
    are checked against the course and the shelf by `leg_overrides`."""
    parts = key.split(".", 2)
    setting = parts[0]
    if setting == NUDGE:
        if len(parts) != 3 or not parts[2].strip():
            raise ValueError(
                f"{where}: {key!r} names no product; expected "
                f"{NUDGE}.<leg>.<product>"
            )
    elif setting not in PER_LEG or len(parts) != 2:
        raise ValueError(_not_a_setting(key, where))
    try:
        leg = int(parts[1])
    except ValueError:
        raise ValueError(
            f"{where}: {key!r} names leg {parts[1]!r}, which is not a number"
        ) from None
    kind = SCALARS.get(setting, int)
    return LegSetting(
        leg=leg,
        setting=setting,
        value=_parse(kind, key, value, where),
        product=parts[2].strip() if setting == NUDGE else None,
        line=line,
    )


def leg_overrides(
    cp: Checkpoint, legs: list[Leg], products: list[Product]
) -> dict[int, LegOverride]:
    """The file's per-leg rows, checked against this course and this shelf.

    Raises:
        ValueError: On a leg that does not exist; a dotted credit on a leg that
            does not start at a station; a product not on the shelf; a nudge on
            a drink-mix product, naming the key that does the job instead; a
            negative drink-mix count; or a drink-mix count on a shelf with no
            drink mix. Every message names the file and the line.
    """
    by_index = {leg.index: leg for leg in legs}
    names = [p.name for p in products]
    has_mix = any(p.is_drink_mix for p in products)
    credit: dict[int, float] = {}
    mix: dict[int, int] = {}
    nudges: dict[int, list[int]] = {}

    for row in cp.legs:
        where = "{} line {}".format(cp.source, row.line)
        leg = by_index.get(row.leg)
        if leg is None:
            raise ValueError(
                "{}: {} names leg {}, which does not exist; legs are {}".format(
                    where, row.key, row.leg,
                    ", ".join(str(k) for k in sorted(by_index))))
        if row.setting == "station_carbs_g":
            if leg.start_station is None:
                raise ValueError(
                    "{}: {} is a credit on a leg that starts at {}, where "
                    "there is nothing to eat".format(
                        where, row.key, leg.start_name))
            credit[row.leg] = float(row.value)
        elif row.setting == "drink_mix_per_leg":
            if row.value < 0:
                raise ValueError("{}: {} is {}; a count cannot be "
                                 "negative".format(where, row.key, row.value))
            if row.value and not has_mix:
                raise ValueError("{}: {} but the shelf carries no drink "
                                 "mix".format(where, row.key))
            mix[row.leg] = int(row.value)
        else:
            if row.product not in names:
                raise ValueError(
                    "{}: {!r} is not on the shelf; expected one of {}".format(
                        where, row.product, ", ".join(names)))
            k = names.index(row.product)
            if products[k].is_drink_mix:
                raise ValueError(
                    "{}: {} is drink mix and is not nudged; set it with "
                    "drink_mix_per_leg.{}".format(where, row.product, row.leg))
            nudges.setdefault(row.leg, [0] * len(products))[k] = int(row.value)

    return {
        i: LegOverride(
            station_carbs_g=credit.get(i),
            drink_mix=mix.get(i),
            nudges=tuple(nudges.get(i, ())),
        )
        for i in sorted(set(credit) | set(mix) | set(nudges))
    }


def _number(value: float | int) -> str:
    """500.0 in a file the runner reads is noise."""
    return "{:g}".format(value)


def _field(text: str) -> str:
    """Quote a field the way `csv.reader` expects, only when it has to.

    A product or kit name may carry a comma -- "Hula Hoops, mini pack" does --
    and unquoted it would split into a second column on the way back in.
    """
    if any(c in text for c in ',"\r\n'):
        return '"' + text.replace('"', '""') + '"'
    return text


#: The order per-leg rows are written in. The page writes the same order.
_ORDER = {"station_carbs_g": 0, "drink_mix_per_leg": 1, NUDGE: 2}


def dumps(cp: Checkpoint) -> str:
    """The file the page writes, written from Python.

    The browser produces this same text with a `Blob`, so this function is the
    contract between the two. If one changes, change both. Masters first, then
    per-leg credits, counts and nudges, each by leg; nudges within a leg keep
    the order they were given, which the page gives in shelf order.
    """
    lines = [",".join(_HEADER)]
    for name in SCALARS:
        value = getattr(cp, name)
        if value is not None:
            lines.append("{},{}".format(name, _number(value)))
    for row in sorted(cp.legs, key=lambda r: (_ORDER[r.setting], r.leg)):
        lines.append("{},{}".format(_field(row.key), _number(row.value)))
    for name in cp.exclude_gear:
        lines.append("exclude_gear,{}".format(_field(name)))
    return "\n".join(lines) + "\n"
