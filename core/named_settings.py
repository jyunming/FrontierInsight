"""The settings of a study as a check of its results needs them: how many a place in a result names, whether a setting is one
of them, and what FI's record holds there, worked out from the axes and from the record and never from a list of settings.

A result names settings by the values it gives (``load=1.5`` is every setting with that load). The settings of a number that
each run gives per compared value are the plan's settings times every combination of what the run compares, and that product
can be far larger than anything that ran: a study of 23 settings had 1,933,932 of them, of which its record held about
70,000. Building the product to look a few of them up stopped the study after its whole run. Here a set of settings is the
values that are fixed (:class:`Named`); its size is a product of numbers of values, membership is read off the values, and
what was recorded there is found in the record by those values (:class:`Record`). Each answer is the one the full list gives.

Settings are keyed as :func:`core.run_manifest._canonicalize_cell` keys them: a frozenset of ``(axis, value)`` pairs.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Iterator

Cell = frozenset  # of (axis, value) pairs


class Settings:
    """All settings of a study's grid: every combination of its values, or, with sub-studies, the settings of each part."""

    def __init__(self, grid: dict[str, list[Any]], freeze: Callable[[Any], Any]) -> None:
        self.values: dict[str, dict[Any, None]] = {a: dict.fromkeys(freeze(v) for v in vs) for a, vs in grid.items()}
        #: For each part of a study with sub-studies, the values every axis takes in it; ``None`` for a plain grid.
        self.parts: list[dict[str, frozenset[Any]]] | None = None
        if getattr(grid, "sub_studies", None):
            from . import optimise_search as _search

            found = [{a: frozenset(freeze(grid[a][i]) for i in picked)
                      for a, picked in zip(grid, _search._axis_choices(grid, sub))} for sub in grid.sub_studies]
            self.parts = [p for i, p in enumerate(found) if p not in found[:i]]
        self._sizes: dict[Cell, int] = {}

    def named(self, pairs: Iterable[tuple[str, Any]] = ()) -> "Named":
        """The settings that have every value of ``pairs`` (all of them with none)."""
        return Named(self, frozenset(pairs))

    def has(self, cell: Cell) -> bool:
        """Whether a whole setting, its values already the grid's own, is one the study has (a part of it, for sub-studies)."""
        return self.parts is None or any(all(v in part[a] for a, v in cell) for part in self.parts)

    def size(self, pairs: Cell) -> int:
        """How many settings have every value of ``pairs``; a setting two parts share is counted once."""
        fixed = dict(pairs)
        if len(fixed) < len(pairs) or any(a not in self.values or v not in self.values[a] for a, v in pairs):
            return 0
        if self.parts is None:
            return math.prod(len(vs) for a, vs in self.values.items() if a not in fixed)
        if len(fixed) == len(self.values):
            return int(self.has(pairs))
        if pairs not in self._sizes:
            self._sizes[pairs] = self.size_together([pairs])
        return self._sizes[pairs]

    def size_together(self, places: Iterable[Cell]) -> int:
        """How many settings have every value of at least one of ``places``, one that several name counted once. Worked out one
        axis at a time (the values of an axis that the same places have count alike), so nothing is listed."""
        boxes = []
        for pairs in dict.fromkeys(places):
            fixed = dict(pairs)
            if len(fixed) == len(pairs) and all(a in self.values and v in self.values[a] for a, v in pairs):
                for part in self.parts or [self.values]:
                    if all(v in part[a] for a, v in pairs):
                        boxes.append({a: (fixed[a],) if a in fixed else vs for a, vs in part.items()})
        axes = list(self.values)
        known: dict[tuple[int, frozenset[int]], int] = {}

        def count(at: int, those: frozenset[int]) -> int:
            if at == len(axes) or not those:
                return int(bool(those))
            if (at, those) not in known:
                having: dict[Any, list[int]] = {}
                everywhere = []  # the places that take every value of this axis
                for k in those:
                    vs = boxes[k][axes[at]]
                    if len(vs) == len(self.values[axes[at]]):
                        everywhere.append(k)
                    else:
                        for v in vs:
                            having.setdefault(v, []).append(k)
                alike: dict[frozenset[int], int] = {frozenset(everywhere): len(self.values[axes[at]]) - len(having)}
                for ks in having.values():
                    one = frozenset([*ks, *everywhere])
                    alike[one] = alike.get(one, 0) + 1
                known[at, those] = sum(n * count(at + 1, one) for one, n in alike.items() if n)
            return known[at, those]

        return count(0, frozenset(range(len(boxes))))

    def only(self, pairs: Cell) -> Cell | None:
        """The one setting that has every value of ``pairs``; ``None`` when there are none or several."""
        if self.size(pairs) != 1:
            return None
        fixed = dict(pairs)
        if self.parts is None:
            return frozenset((a, fixed[a] if a in fixed else next(iter(vs))) for a, vs in self.values.items())
        part = next(p for p in self.parts if all(vs if a not in fixed else fixed[a] in vs for a, vs in p.items()))
        return frozenset((a, fixed[a] if a in fixed else next(iter(vs))) for a, vs in part.items())


class Named:
    """The settings of a study that have every value of :attr:`pairs`. True when there is at least one."""

    __slots__ = ("settings", "pairs", "size")

    def __init__(self, settings: Settings, pairs: Cell) -> None:
        self.settings, self.pairs, self.size = settings, pairs, settings.size(pairs)

    def __bool__(self) -> bool:
        return self.size > 0

    def __contains__(self, cell: Any) -> bool:
        return self.size > 0 and self.pairs <= cell and self.settings.has(cell)

    def only(self) -> Cell | None:
        """The one setting this is, or ``None``."""
        return self.settings.only(self.pairs)

    def inside(self, other: "Named") -> bool:
        """Whether these are some of the settings of ``other``, and not all of them."""
        return 0 < self.size < other.size and self.settings.size(self.pairs | other.pairs) == self.size

    def among(self, by_setting: "BySetting") -> list[Any]:
        """What ``by_setting`` has at these settings."""
        return [by_setting[c] for c in by_setting.at(self)]


class BySetting(dict):
    """Something per whole setting (FI's record of one number, a count of trials), found by any of the settings' values. An
    index for each set of axes asked about is made once, so a question costs what it finds, not the size of the record."""

    _index: dict[frozenset[str], dict[Cell, list[Cell]]] | None = None

    def with_values(self, pairs: Cell) -> list[Cell]:
        """The settings in it that have every value of ``pairs``, also those the study's parts do not have."""
        axes = frozenset(a for a, _v in pairs)
        if self._index is None:
            self._index = {}
        if axes not in self._index:
            found: dict[Cell, list[Cell]] = {}
            for cell in self:
                found.setdefault(frozenset(p for p in cell if p[0] in axes), []).append(cell)
            self._index[axes] = found
        return self._index[axes].get(pairs, [])

    def at(self, named: Named) -> Iterator[Cell]:
        """The settings in it that are among ``named``."""
        return (c for c in self.with_values(named.pairs) if named.settings.has(c)) if named else iter(())


class Places:
    """Places in a result that each name some settings (:class:`Named`), added one at a time, none of the settings listed:
    which of them a further place agrees with, whether it shares a setting with one, and whether a whole setting is in one."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._by_axes: dict[frozenset[str], list[Cell]] = {}  # the places, by the axes they fix
        self._index: dict[tuple[frozenset[str], frozenset[str]], dict[Cell, list[Cell]]] = {}

    @staticmethod
    def _on(pairs: Cell, axes: frozenset[str]) -> Cell:
        return frozenset(p for p in pairs if p[0] in axes)

    def add(self, named: Named) -> None:
        axes = frozenset(a for a, _v in named.pairs)
        self._by_axes.setdefault(axes, []).append(named.pairs)
        for (theirs, shared), index in self._index.items():
            if theirs == axes:
                index.setdefault(self._on(named.pairs, shared), []).append(named.pairs)

    def agreeing(self, pairs: Cell) -> Iterator[Cell]:
        """The places added (the values each fixes) that fix no axis at another value than ``pairs`` does."""
        mine = frozenset(a for a, _v in pairs)
        for theirs, places in self._by_axes.items():
            shared = theirs & mine
            if (theirs, shared) not in self._index:
                index: dict[Cell, list[Cell]] = {}
                for p in places:
                    index.setdefault(self._on(p, shared), []).append(p)
                self._index[theirs, shared] = index
            yield from self._index[theirs, shared].get(self._on(pairs, shared), ())

    def shares(self, named: Named) -> bool:
        """Whether one of the settings of ``named`` is named by one of them."""
        return bool(named) and any(self._settings.size(p | named.pairs) for p in self.agreeing(named.pairs))

    def __contains__(self, cell: Cell) -> bool:
        return self._settings.has(cell) and any(True for _p in self.agreeing(cell))
