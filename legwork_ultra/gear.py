"""The kit list, and the one number it exists to produce.

This module weighs kit. It does not advise on kit: nothing here judges whether a
jacket is warm enough, a list race-legal or a kit complete. That is the same
boundary already drawn around sodium, which is reported and never solved, and
around fluid, which is reported and never prescribed.

Race-agnostic by construction. It reads a CSV of items and grams and knows
nothing about courses, dates or food -- `pack_weight_g` takes grams as a float so
that this module never imports `nutrition`.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from pathlib import Path

#: Where a thing is during the race. Only the first is on your back.
PACK = "pack"
WORN = "worn"
HAND = "hand"
CARRIED = (PACK, WORN, HAND)

#: Spellings the `carried` column may use. Widen this table; never special-case
#: a spelling in the loader. The vest itself counts as `pack` -- its grams are on
#: your back like everything inside it -- while `worn` is what is on your body
#: and would be there with or without a race.
CARRIED_ALIASES = {
    "pack": PACK,
    "vest": PACK,
    "bag": PACK,
    "rucksack": PACK,
    "back": PACK,
    "worn": WORN,
    "wearing": WORN,
    "on": WORN,
    "body": WORN,
    "hand": HAND,
    "hands": HAND,
    "held": HAND,
    "poles": HAND,
}

#: Spellings of a yes and a no, for the same reason.
MANDATORY_ALIASES = {
    "yes": True, "y": True, "true": True, "1": True,
    "no": False, "n": False, "false": False, "0": False,
}

REQUIRED_COLUMNS = ("item", "grams", "carried", "mandatory")


@dataclass(frozen=True)
class GearItem:
    """One line of the kit list.

    `mandatory` carries no weight of its own; it exists so it is obvious at a
    glance which grams are arguable.
    """

    name: str
    grams: float
    carried: str
    mandatory: bool


@dataclass(frozen=True)
class GearList:
    """A kit list, in the order the runner wrote it."""

    items: tuple[GearItem, ...]

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):
        return iter(self.items)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.items)

    def group(self, carried: str) -> tuple[GearItem, ...]:
        """The items in one place, keeping the file's order."""
        return tuple(item for item in self.items if item.carried == carried)

    def weight_g(self, carried: str | None = None) -> float:
        """Grams in one place, or on the whole list."""
        return sum(
            item.grams for item in self.items
            if carried is None or item.carried == carried
        )

    @property
    def pack_g(self) -> float:
        return self.weight_g(PACK)

    @property
    def worn_g(self) -> float:
        return self.weight_g(WORN)

    @property
    def hand_g(self) -> float:
        return self.weight_g(HAND)

    @property
    def total_g(self) -> float:
        return self.weight_g()

    @property
    def mandatory_g(self) -> float:
        return sum(item.grams for item in self.items if item.mandatory)

    @property
    def optional_g(self) -> float:
        return sum(item.grams for item in self.items if not item.mandatory)

    def excluding(self, names) -> GearList:
        """The same list without the named items.

        Raises:
            ValueError: If a name matches nothing. A silent no-op here would let
                a misspelt exclusion quietly leave 480 g in a figure the runner
                thinks they took out of it.
        """
        wanted = list(names)
        unknown = [name for name in wanted if name not in self.names]
        if unknown:
            raise ValueError(
                "no gear item named {}; the list has {}".format(
                    ", ".join(repr(n) for n in unknown),
                    ", ".join(repr(n) for n in self.names),
                )
            )
        return replace(
            self,
            items=tuple(i for i in self.items if i.name not in set(wanted)),
        )


def load_gear(path: str | Path) -> GearList:
    """Read a kit list.

    Raises:
        ValueError: If the file is empty, a required column is missing, an item
            has no name or appears twice, a weight will not parse or is not
            positive, or a `carried` or `mandatory` spelling is not in the alias
            tables. Each message names the file and the line -- the failure to
            avoid is a KeyError from inside a parser, which names a dictionary
            key rather than the file the runner has to fix.
    """
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
        header = tuple(rows[0]) if rows else ()

    if not rows:
        raise ValueError(f"{path.name} lists no gear")

    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
        raise ValueError(
            f"{path.name} is missing required column(s): {', '.join(missing)}"
        )

    items: list[GearItem] = []
    seen: set[str] = set()
    for n, row in enumerate(rows, start=2):
        name = (row["item"] or "").strip()
        if not name:
            raise ValueError(f"{path.name} line {n}: item has no name")
        if name in seen:
            raise ValueError(
                f"{path.name} line {n}: {name!r} is listed twice; an exclusion "
                f"matches this column exactly, so names have to be unique"
            )
        seen.add(name)

        try:
            grams = float(row["grams"])
        except (TypeError, ValueError):
            raise ValueError(
                f"{path.name} line {n}: grams is not a number "
                f"({row['grams']!r})"
            ) from None
        if grams <= 0:
            raise ValueError(f"{path.name} line {n}: grams must be positive")

        spelling = (row["carried"] or "").strip().lower()
        if spelling not in CARRIED_ALIASES:
            raise ValueError(
                f"{path.name} line {n}: carried {spelling!r} is not one of "
                f"{', '.join(sorted(CARRIED_ALIASES))}"
            )

        flag = (row["mandatory"] or "").strip().lower()
        if flag not in MANDATORY_ALIASES:
            raise ValueError(
                f"{path.name} line {n}: mandatory {flag!r} is not a yes or a no"
            )

        items.append(GearItem(
            name=name,
            grams=grams,
            carried=CARRIED_ALIASES[spelling],
            mandatory=MANDATORY_ALIASES[flag],
        ))

    return GearList(items=tuple(items))


def pack_weight_g(food_g: float, gear: GearList | None = None) -> float:
    """What is on your back: the food plus the gear inside the pack.

    Fluid is not a parameter, and that is the claim rather than an omission. The
    course has eight refill points, so no race-scale volume is ever carried, and
    folding a litre into a figure meant to be quotable would inflate it. The
    litre leaving a station is reported on its own line instead.

    Worn and in-hand items are excluded for the same kind of reason: shoes are on
    your feet and poles are in your hands. They are counted and displayed, never
    added in.
    """
    return food_g + (gear.pack_g if gear is not None else 0.0)
