# SPDX-License-Identifier: Apache-2.0
"""The result type every check returns."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CheckResult:
    """One check, reported on its own.

    ``passed`` is True only when ``value`` is a finite number and it meets
    ``cutoff`` in the stated ``direction``. The constructor enforces this:
    a non-finite value, or a call with ``reason`` set, can never yield
    ``passed=True``.

    Attributes:
        name: short check name.
        value: the computed statistic (may be NaN or inf when not computable).
        cutoff: the conventional cutoff the value is compared to.
        direction: ">=" (higher is better) or "<=" (lower is better).
        passed: whether value meets cutoff.
        source: citation of the published method.
        lesson_slug: slug of a lesson that explains the check.
        reason: why the check could not pass (None when it ran normally).
        details: extra numbers (inputs, intermediate values).
    """

    name: str
    value: float
    cutoff: float
    direction: str
    source: str
    lesson_slug: str
    passed: bool = field(init=False)
    reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.direction not in (">=", "<="):
            raise ValueError("direction must be '>=' or '<='")
        value = float(self.value)
        cutoff = float(self.cutoff)
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "cutoff", cutoff)
        ok = False
        if self.reason is None and math.isfinite(value) and not math.isnan(cutoff):
            ok = value >= cutoff if self.direction == ">=" else value <= cutoff
        if not ok and self.reason is None and not math.isfinite(value):
            object.__setattr__(self, "reason", "value is not a finite number")
        object.__setattr__(self, "passed", bool(ok))


def not_run(name: str, cutoff: float, direction: str, source: str,
            lesson_slug: str, reason: str) -> CheckResult:
    """A result for a check that could not run. It never passes."""
    return CheckResult(name=name, value=float("nan"), cutoff=cutoff,
                       direction=direction, source=source,
                       lesson_slug=lesson_slug, reason=reason)
