"""How firm the TTD trim is: the overlay's rule, re-run on resampled trading days.

A sample covariance from a few weeks of returns is noisy, so the size of the cut is
too. This draws the days with replacement, rebuilds the covariance and the cut each
time, and reports the middle 90% of the cuts. It is the expensive step of this example,
which makes it the one worth saving: with unchanged data, a later session gets the
stored result.
"""

from __future__ import annotations

import random

from elbi_core import Artifact, Context, Dataset, derivation, serve

from .cov_matrix import covariance, panel
from .risk_overlay import variance_cuts

RESAMPLES = 10_000


@derivation(
    inputs={"returns": Dataset("returns"), "positions": Dataset("positions")},
    serve=serve.json(),
)
def cut_range(ctx: Context) -> Artifact:
    """How much TTD to trim, with a 90% bootstrap range over trading days."""
    dates, series = panel(ctx.input("returns").rows)
    weights = {
        row["symbol"]: float(row["weight"]) for row in ctx.input("positions").rows
    }

    def ttd_cut(days: list[int]) -> float:
        sample = {s: [values[i] for i in days] for s, values in series.items()}
        cuts, _ = variance_cuts(covariance(sample), weights)
        return abs(cuts.get("TTD", 0.0))

    n = len(dates)
    rng = random.Random(0)  # noqa: S311 - a resampling seed, not a secret
    draws = sorted(ttd_cut(rng.choices(range(n), k=n)) for _ in range(RESAMPLES))
    return Artifact.json(
        {
            "as_of": dates[-1],
            "trim_ttd": round(ttd_cut(list(range(n))), 4),
            "range_90": [
                round(draws[int(0.05 * RESAMPLES)], 4),
                round(draws[int(0.95 * RESAMPLES)], 4),
            ],
            "resamples": RESAMPLES,
        }
    )
