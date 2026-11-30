"""Extrapolation gate: is a prediction being made outside the training support?

A model is only trustworthy within the region its training data covered; a prediction
for a point outside that region is extrapolation, and the model's behaviour there is
unconstrained. This gate checks a query point two ways: per-feature, whether each value
lies within the observed range, and jointly, whether its Mahalanobis distance from the
training distribution exceeds the chi-square bound (which also catches a point that is
in-range on every feature but in an unobserved *combination*).
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal
from typing import Any

from ._numerics import _chi2_sf, _dot, _frame, _inv
from ._report import Check, VerificationReport


def verify_extrapolation(
    rows: Sequence[dict[str, Any]],
    features: Sequence[str],
    query: Mapping[str, float | str],
    *,
    ranges: Mapping[str, Sequence[float | str]] | None = None,
) -> VerificationReport:
    """Verify that ``query`` lies within the training support of ``features``.

    A string query value is a level of a categorical feature, in support only if the
    data has it exactly; the numeric features are then checked on the rows at the
    queried levels, since a value common overall can be unseen at one level. Rows
    that are only a sample understate the support, so ``ranges`` can replace a
    feature's observed bounds with ``(low, high)`` or its levels with a list. A
    supplied range holds at every level, and the Mahalanobis check still runs on the
    rows, so a point far from them is unsound even inside it.

    The verdict is ``unsound`` (the point is outside the range of a feature, at an
    unseen level or combination of levels, or its Mahalanobis distance exceeds the
    0.975 chi-square bound; the model is extrapolating and its output there is not
    supported by data), ``sound`` (within support), or ``inconclusive`` (too few rows
    or an input it cannot check, named in the caveats).
    """
    feats = [f for f in features if f in query]
    # a string or non-iterable becomes [], which _unusable rejects as malformed
    supplied = {
        f: list(b) if isinstance(b, Iterable) and not isinstance(b, str) else []
        for f, b in (ranges or {}).items()
    }
    notes = [
        f"ranges['{f}'] names no queried feature" for f in supplied if f not in feats
    ]
    notes += [
        note
        for f in feats
        if (note := _unusable(f, query[f], supplied.get(f), rows)) is not None
    ]
    if notes:
        return _inconclusive(*notes)
    cats = {f: str(query[f]) for f in feats if isinstance(query[f], str)}
    nums = [f for f in feats if f not in cats]
    kept = [r for r in rows if all(_level(r.get(f)) for f in cats)] if cats else rows
    data, n = _frame(kept, nums)
    if n < 30 or len(feats) < 1:
        return _inconclusive("need at least 30 rows and one queried feature in support")
    unseen: dict[str, str] = {}
    never = False
    if cats:
        seen = {f: {_level(r.get(f)) for r in rows} for f in cats}
        unseen = {f: v for f, v in cats.items() if v not in supplied.get(f, seen[f])}
        at = [r for r in kept if all(_level(r.get(f)) == v for f, v in cats.items())]
        never = not unseen and not at and all(v in seen[f] for f, v in cats.items())
        if not (unseen or never):
            data, n = _frame(at, nums)
            if n < 30:
                return _inconclusive(f"{n} rows at {cats}: need at least 30")
    outside = []
    d2 = None
    if not (unseen or never):
        point = {f: float(query[f]) for f in nums}
        for f in nums:
            low, high = map(float, supplied.get(f) or (min(data[f]), max(data[f])))
            if not low <= point[f] <= high:
                outside.append(f)
        d2 = _mahalanobis2(data, nums, point) if nums else None
    # Mahalanobis^2 is chi-square with len(nums) df under approximate normality
    joint_out = d2 is not None and _chi2_sf(d2, len(nums)) < 0.025
    extrapolating = bool(unseen or never or outside) or joint_out
    where = f" at {cats}" if cats else ""
    if unseen:
        detail = f"unseen level on {unseen}"
    elif never:
        detail = f"the levels {cats} never occur together"
    elif outside:
        detail = f"outside the observed range on {outside}"
    elif d2 is not None:
        detail = f"Mahalanobis D² = {d2:.1f}"
    else:
        detail = "within range" if nums else "seen"
    if cats and not (unseen or never):
        detail += f"{where} ({n} rows)"
    used = [f for f in feats if f in supplied]
    if used:
        detail += f" (supplied ranges for {used})"
    checks = (Check("in-support", not extrapolating, detail),)
    tail = ": the model is extrapolating and its prediction there is unsupported"
    if unseen:
        pivotal: str | None = f"the query is at an unseen level on {unseen}{tail}"
    elif never:
        pivotal = f"the levels {cats} each occur but never together{tail}"
    elif outside:
        pivotal = f"the query is outside the training range on {outside}{where}{tail}"
    elif joint_out:
        pivotal = (
            "the query is within range on each feature but far from the training "
            f"data{where} (Mahalanobis): still extrapolation"
        )
    else:
        pivotal = None
    verdict = "unsound" if extrapolating else "sound"
    return VerificationReport(verdict, d2 or 0.0, True, checks, pivotal, ())


def _inconclusive(*caveats: str) -> VerificationReport:
    return VerificationReport("inconclusive", 0.0, False, (), None, caveats)


def _level(value: Any) -> str:
    return "" if value is None else str(value)


def _bound(value: Any) -> bool:
    return (
        isinstance(value, numbers.Real | Decimal)
        and not isinstance(value, bool)
        and not math.isnan(value)
    )


def _unusable(
    f: str,
    value: Any,
    bounds: Sequence[float | str] | None,
    rows: Sequence[dict[str, Any]],
) -> str | None:
    if isinstance(value, str):
        if not value:
            return f"'{f}' is queried with an empty value: pass one of its levels"
        if bounds is None:
            cells = [r for r in rows if _level(r.get(f))]
            if cells and _frame(cells, [f])[1] == len(cells):
                return (
                    f"'{f}' is numeric in the data but queried with text "
                    f"{value!r}: pass a number, or list its levels in ranges"
                )
        elif not bounds or not all(isinstance(b, str) for b in bounds):
            return (
                f"'{f}' is queried with text {value!r}: pass a number, or list its "
                f"levels as strings in ranges['{f}']"
            )
    elif not _bound(value):
        return f"'{f}' is queried with {value!r}: pass a number, or a level as a string"
    elif bounds is not None and (
        len(bounds) != 2
        or not all(_bound(b) for b in bounds)
        or not float(bounds[0]) <= float(bounds[1])
    ):
        return f"ranges['{f}'] must be a (low, high) pair of numbers with low <= high"
    return None


def _mahalanobis2(
    data: dict[str, list[float]], feats: Sequence[str], query: dict[str, float]
) -> float | None:
    """Squared Mahalanobis distance of ``query`` from the training distribution."""
    k = len(feats)
    n = len(data[feats[0]])
    means = {f: math.fsum(data[f]) / n for f in feats}
    cov = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(i, k):
            fi, fj = feats[i], feats[j]
            c = math.fsum(
                (data[fi][r] - means[fi]) * (data[fj][r] - means[fj]) for r in range(n)
            ) / (n - 1)
            cov[i][j] = cov[j][i] = c
    for i in range(k):  # ridge for numerical stability / singular covariance
        cov[i][i] += 1e-9
    inv = _inv(cov)
    if inv is None:
        return None
    delta = [query[f] - means[f] for f in feats]
    return _dot(delta, [_dot(inv[i], delta) for i in range(k)])
