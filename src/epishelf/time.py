"""Explicit integer-nanosecond indices and clock-aware sample selection."""

from __future__ import annotations

import operator
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np

from .core import DataError


@dataclass(frozen=True)
class TimeIndex:
    ns: np.ndarray[Any, np.dtype[np.integer]]  # int64 once constructed
    clock: str
    provenance: dict[str, Any] = field(default_factory=dict)  # JSON values

    def __post_init__(self) -> None:
        values = np.asarray(self.ns)
        if values.ndim != 1 or values.dtype.kind not in "iu":
            raise DataError("Time indices require a one-dimensional integer nanosecond array")
        if values.size and (int(values.min()) < -(2**63) or int(values.max()) >= 2**63):
            raise DataError("Nanosecond values exceed signed int64")
        values = values.astype(np.int64, copy=True)
        if np.any(values[1:] <= values[:-1]):
            raise DataError("Time index must be strictly increasing; duplicate timestamps are ambiguous")
        values.flags.writeable = False
        object.__setattr__(self, "ns", values)
        if not self.clock:
            raise DataError("Time index requires a declared clock")


@dataclass(frozen=True)
class ClockMap:
    source: str
    target: str
    offset_ns: int = 0
    numerator: int = 1
    denominator: int = 1
    provenance: str = "caller-declared"

    def apply(self, index: TimeIndex) -> TimeIndex:
        if index.clock != self.source or self.numerator <= 0 or self.denominator <= 0:
            raise DataError("Invalid clock mapping")
        scale = Fraction(operator.index(self.numerator), operator.index(self.denominator))
        values = [int(t) * scale + operator.index(self.offset_ns) for t in index.ns]
        if any(t.denominator != 1 for t in values):
            raise DataError("Clock mapping loses sub-nanosecond precision")
        try:
            mapped = np.asarray([int(t) for t in values], dtype=np.int64)
        except OverflowError as error:
            raise DataError("Mapped clock exceeds signed nanoseconds") from error
        return TimeIndex(mapped, self.target, {"clock_map": self.provenance, "source": index.provenance})


@dataclass(frozen=True)
class Alignment:
    policy: str = "exact"
    tolerance_ns: int = 0
    causal: bool = False

    def __post_init__(self) -> None:
        if self.policy not in {"exact", "previous", "nearest"}:
            raise ValueError("Alignment policy must be exact, previous, or nearest")
        if operator.index(self.tolerance_ns) < 0:
            raise ValueError("Alignment tolerance must be nonnegative")


def select_times(
    index: TimeIndex, queries: Iterable[int], anchor_ns: int, alignment: Alignment
) -> tuple[int | None, ...]:
    """Return source ordinals or None; nearest ties choose the earlier sample."""
    values = index.ns
    if alignment.causal:
        values = values[: int(np.searchsorted(values, anchor_ns, side="right"))]
    result = []
    for query in queries:
        position = int(np.searchsorted(values, query, side="left"))
        if alignment.policy == "previous":
            candidates = [position if position < len(values) and int(values[position]) == query else position - 1]
        elif alignment.policy == "exact":
            candidates = [position] if position < len(values) and int(values[position]) == query else []
        else:
            candidates = [position - 1, position]
        candidates = [
            i for i in candidates if 0 <= i < len(values) and (not alignment.causal or int(values[i]) <= anchor_ns)
        ]
        chosen = min(candidates, key=lambda i: (abs(int(values[i]) - query), int(values[i]))) if candidates else None
        if chosen is not None and abs(int(values[chosen]) - query) > alignment.tolerance_ns:
            chosen = None
        result.append(chosen)
    return tuple(result)
