"""A trim-to-target variance overlay, served fresh on every call.

House rule, stated plainly so it fits in one function: no single name should
carry more than ``TARGET_MAX_VARIANCE_SHARE`` of the book's variance. A name
over that line gets trimmed in proportion to how far over it is; nothing else
in the book moves. This is illustrative, not a production sizing model -- the
point of this example is that the *inputs* are current, not that the rule is
sophisticated.

Because this derivation's only inputs are ``cov_matrix`` (itself built fresh
from ``returns.csv``) and the ``positions`` dataset, every call reflects
whatever is in those files right now. There is no cached "yesterday" answer
sitting in a skill file waiting to go stale.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping

from elbi_core import Artifact, Context, Dataset, derivation, serve

from .cov_matrix import cov_matrix

TRADING_DAYS_PER_YEAR = 252
# No single name carries more than ~a quarter of book variance.
TARGET_MAX_VARIANCE_SHARE = 0.28


def variance_cuts(
    matrix: Mapping[str, Mapping[str, float]], weights: Mapping[str, float]
) -> tuple[dict[str, float], float]:
    """The trims the house rule asks for, and the book's daily variance."""
    # (Sigma w)_a for each name, then the book's variance w^T Sigma w.
    sigma_w = {
        a: sum(cov * weights.get(b, 0.0) for b, cov in row.items())
        for a, row in matrix.items()
    }
    variance = sum(weights.get(a, 0.0) * sigma_w[a] for a in matrix)
    cuts: dict[str, float] = {}
    for symbol in matrix:
        share = weights.get(symbol, 0.0) * sigma_w[symbol] / variance
        if share > TARGET_MAX_VARIANCE_SHARE:
            over_target = (share - TARGET_MAX_VARIANCE_SHARE) / share
            cuts[symbol] = -round(weights[symbol] * over_target, 4)
    return cuts, variance


@derivation(
    inputs={"cov": cov_matrix, "positions": Dataset("positions")},
    serve=serve.json(),  # no title: the tool's text content is plain JSON to parse
)
def risk_overlay(ctx: Context) -> Artifact:
    """Recompute gross vol and any variance-share cuts from current data."""
    cov_artifact = ctx.input("cov")
    cov = cov_artifact.value
    matrix: dict[str, dict[str, float]] = cov["cov"]

    positions = ctx.input("positions").rows
    weights = {row["symbol"]: float(row["weight"]) for row in positions}

    cuts, portfolio_var = variance_cuts(matrix, weights)
    gross_vol = math.sqrt(portfolio_var * TRADING_DAYS_PER_YEAR)

    # A content tag naming exactly which covariance computation this answer
    # came from -- so "which numbers produced this cut" is never a guess.
    digest = json.dumps(matrix, sort_keys=True).encode()
    cov_hash = hashlib.sha256(digest).hexdigest()[:8]

    return Artifact.json(
        {
            "as_of": cov["as_of"],
            "gross_vol": round(gross_vol, 4),
            "cuts": cuts,
            "source": f"cov_matrix@{cov_hash}",
        }
    )
