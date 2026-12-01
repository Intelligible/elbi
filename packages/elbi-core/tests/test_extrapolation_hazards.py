"""Validation of the extrapolation and proportional-hazards gates."""

from __future__ import annotations

import random
import statistics
from decimal import Decimal
from typing import Any

import numpy as np
import pytest

from elbi_core.verification import (
    Check,
    VerificationReport,
    verify_extrapolation,
    verify_proportional_hazards,
)

N = 400


def _rows(maker) -> list[dict[str, str]]:
    return [
        {
            k: (str(round(v, 4)) if isinstance(v, int | float) else str(v))
            for k, v in row.items()
        }
        for row in maker
    ]


def test_in_support_query_is_sound() -> None:
    rng = random.Random(0)
    rows = _rows({"a": rng.gauss(0, 1), "b": rng.gauss(0, 1)} for _ in range(N))
    assert (
        verify_extrapolation(rows, ["a", "b"], {"a": 0.2, "b": -0.3}).verdict == "sound"
    )


def test_out_of_range_query_is_unsound() -> None:
    rng = random.Random(1)
    rows = _rows({"a": rng.gauss(0, 1), "b": rng.gauss(0, 1)} for _ in range(N))
    report = verify_extrapolation(rows, ["a", "b"], {"a": 12.0, "b": 0.0})
    assert report.verdict == "unsound"
    assert "a" in (report.pivotal or "")


def test_unobserved_combination_is_unsound() -> None:
    # a and b are tightly positively correlated; (a high, b low) is in-range per feature
    # but never observed together -> Mahalanobis flags it
    rng = random.Random(2)
    rows = _rows(
        {"a": (z := rng.gauss(0, 1)) + rng.gauss(0, 0.05), "b": z + rng.gauss(0, 0.05)}
        for _ in range(N)
    )
    report = verify_extrapolation(rows, ["a", "b"], {"a": 2.5, "b": -2.5})
    assert report.verdict == "unsound"


LEVELS = ["month_to_month", "one_year", "two_year"]


def _contracts(n: int = 120) -> list[dict[str, str]]:
    # 3 and 40 are coprime, so each 120 rows give every level each tenure 0..39 once
    return [{"contract": LEVELS[i % 3], "tenure": str(i % 40)} for i in range(n)]


def test_numeric_only_report() -> None:
    # a and b: uncorrelated, mean 0, sample variance 40/39, so D² = (a² + b²) * 39/40
    rows = [
        {"a": str((-1) ** (i + 1)), "b": str(-1 if i % 4 < 2 else 1)} for i in range(40)
    ]
    inside = verify_extrapolation(rows, ["a", "b"], {"a": 0.5, "b": 0.5})
    assert inside.effect == pytest.approx(0.5 * 39 / 40)
    assert inside == VerificationReport(
        "sound",
        inside.effect,
        True,
        (Check("in-support", True, "Mahalanobis D² = 0.5"),),
        None,
        (),
    )
    outside = verify_extrapolation(rows, ["a", "b"], {"a": 2.0, "b": 0.0})
    assert outside.effect == pytest.approx(4 * 39 / 40)
    assert outside == VerificationReport(
        "unsound",
        outside.effect,
        True,
        (Check("in-support", False, "outside the observed range on ['a']"),),
        "the query is outside the training range on ['a']: the model is "
        "extrapolating and its prediction there is unsupported",
        (),
    )


def test_no_queried_feature_is_inconclusive() -> None:
    report = verify_extrapolation(_contracts(), ["tenure"], {"other": 1.0})
    assert report == VerificationReport(
        "inconclusive",
        0.0,
        False,
        (),
        None,
        ("need at least 30 rows and one queried feature in support",),
    )


def test_a_point_on_a_bound_is_in_support() -> None:
    rows = _contracts()

    def verdict(tenure: float, ranges: dict[str, Any] | None = None) -> str:
        return verify_extrapolation(
            rows, ["tenure"], {"tenure": tenure}, ranges=ranges
        ).verdict

    assert verdict(0.0) == verdict(39.0) == "sound"
    assert verdict(-1.0) == verdict(40.0) == "unsound"
    assert verdict(10.0, {"tenure": (10, 10)}) == "sound"


def test_unseen_level_is_unsound_and_named() -> None:
    report = verify_extrapolation(
        _contracts(), ["contract", "tenure"], {"contract": "three_year", "tenure": 20.0}
    )
    assert report.verdict == "unsound"
    for text in (report.checks[0].detail, report.pivotal or ""):
        assert "'contract'" in text and "three_year" in text
        assert "tenure" not in text


def _by_contract() -> list[dict[str, str]]:
    # each tenure and each region occurs at only one contract
    rows = [
        {"contract": "month_to_month", "region": "east", "tenure": str(t % 24)}
        for t in range(48)
    ]
    rows += [
        {"contract": "two_year", "region": "west", "tenure": str(t)}
        for t in range(24, 72)
    ]
    return rows


def _at_two_year(tenure: float, ranges: Any = None) -> VerificationReport:
    query = {"contract": "two_year", "tenure": tenure}
    return verify_extrapolation(
        _by_contract(), ["contract", "tenure"], query, ranges=ranges
    )


def test_numbers_are_checked_on_the_rows_at_the_queried_level() -> None:
    rows = _by_contract()
    assert verify_extrapolation(rows, ["tenure"], {"tenure": 2.0}).verdict == "sound"
    early = _at_two_year(2.0)
    assert early.verdict == "unsound"
    assert "['tenure']" in (early.pivotal or "") and "two_year" in (early.pivotal or "")
    assert _at_two_year(40.0).verdict == "sound"


def test_levels_each_seen_but_never_together_are_unsound() -> None:
    query = {"contract": "two_year", "region": "east", "tenure": 40.0}
    report = verify_extrapolation(_by_contract(), [*query], query)
    assert report.verdict == "unsound"
    assert "never" in report.checks[0].detail


def test_level_only_on_incomplete_rows_is_never_together() -> None:
    # gold is in the data, but only on rows with no region
    rows = [{"plan": "gold", "region": "", "tenure": str(i)} for i in range(40)]
    rows += [{"plan": "basic", "region": "east", "tenure": str(i)} for i in range(40)]
    query = {"plan": "gold", "region": "east", "tenure": 10.0}
    report = verify_extrapolation(rows, [*query], query)
    assert report.verdict == "unsound"
    assert "never" in report.checks[0].detail
    assert "unseen" not in report.checks[0].detail


def test_a_level_with_fewer_than_30_rows_is_inconclusive() -> None:
    rows = [*_by_contract(), {"contract": "three_year", "tenure": "30"}]
    query = {"contract": "three_year", "tenure": 30.0}
    report = verify_extrapolation(rows, ["contract", "tenure"], query)
    assert report.verdict == "inconclusive"
    assert "1 rows at {'contract': 'three_year'}" in report.caveats[0]


def test_report_says_what_was_checked_at_a_level() -> None:
    numeric = _at_two_year(40.0)
    # D² of tenure 40 among the 48 two_year rows (24..71), not among all 96
    assert numeric.effect == pytest.approx(
        (40.0 - 47.5) ** 2 / statistics.variance(range(24, 72))
    )
    level = verify_extrapolation(_by_contract(), ["contract"], {"contract": "two_year"})
    for report in (numeric, level):
        assert "48 rows" in report.checks[0].detail
    assert "within range" not in level.checks[0].detail


def test_categorical_only_query() -> None:
    rows = _contracts()
    seen = verify_extrapolation(rows, ["contract"], {"contract": "two_year"})
    assert (seen.verdict, seen.effect) == ("sound", 0.0)
    padded = verify_extrapolation(rows, ["contract"], {"contract": " two_year "})
    assert padded.verdict == "unsound"
    assert "' two_year '" in (padded.pivotal or "")


@pytest.mark.parametrize(
    ("tenure", "bounds", "before", "after"),
    [(41.0, (0, 72), "unsound", "sound"), (30.0, (0, 24), "sound", "unsound")],
)
def test_supplied_range_replaces_bounds(
    tenure: float, bounds: tuple[int, int], before: str, after: str
) -> None:
    query = {"tenure": tenure}
    assert verify_extrapolation(_contracts(), ["tenure"], query).verdict == before
    report = verify_extrapolation(
        _contracts(), ["tenure"], query, ranges={"tenure": bounds}
    )
    assert report.verdict == after
    assert "supplied ranges for ['tenure']" in report.checks[0].detail


def test_supplied_levels_replace_the_sample_levels() -> None:
    rows = _contracts()
    added = verify_extrapolation(
        rows,
        ["contract"],
        {"contract": "three_year"},
        ranges={"contract": [*LEVELS, "three_year"]},
    )
    # supplied, but no row has it
    assert added.verdict == "inconclusive"
    assert "0 rows at" in added.caveats[0]
    # supplied levels replace the sample's
    narrowed = verify_extrapolation(
        rows, ["contract"], {"contract": "two_year"}, ranges={"contract": ["one_year"]}
    )
    assert narrowed.verdict == "unsound"


def test_query_type_that_does_not_match_the_column_is_inconclusive() -> None:
    rows = _contracts()
    text_for_number = verify_extrapolation(rows, ["tenure"], {"tenure": "20"})
    assert text_for_number.verdict == "inconclusive"
    assert "'tenure'" in text_for_number.caveats[0]
    number_for_text = verify_extrapolation(rows, ["contract"], {"contract": 1.0})
    assert number_for_text.verdict == "inconclusive"
    # the note must point at the value
    ranged = verify_extrapolation(
        rows, ["tenure"], {"tenure": "20"}, ranges={"tenure": (0, 72)}
    )
    assert ranged.verdict == "inconclusive"
    assert "pass a number" in ranged.caveats[0]
    # a numerically coded category is checked as levels once its levels are supplied
    plans = [{"plan": str(i % 2)} for i in range(60)]
    coded = verify_extrapolation(
        plans, ["plan"], {"plan": "1"}, ranges={"plan": ["0", "1"]}
    )
    assert coded.verdict == "sound"


@pytest.mark.parametrize(
    ("query", "bounds"),
    [
        ({"tenure": 20.0}, (30, 10)),
        ({"tenure": 20.0}, (10,)),
        ({"tenure": 20.0}, (0, 10, 20)),
        ({"tenure": 20.0}, ("10", "30")),
        ({"tenure": 0.5}, (False, True)),
        ({"tenure": 20.0}, (float("nan"), 72)),
        ({"tenure": 20.0}, None),
        ({"tenure": 20.0}, 72),
        ({"contract": "one_year"}, None),
        ({"contract": "one_year"}, "one_year"),
        ({"contract": "one_year"}, []),
        ({"contract": "one_year"}, [1, 2]),
    ],
)
def test_malformed_ranges_are_inconclusive(query: dict[str, Any], bounds: Any) -> None:
    (feature,) = query
    report = verify_extrapolation(
        _contracts(), [feature], query, ranges={feature: bounds}
    )
    assert report.verdict == "inconclusive"
    assert f"ranges['{feature}']" in report.caveats[0]


def test_fewer_than_30_usable_rows_is_inconclusive() -> None:
    few = verify_extrapolation(
        _contracts(29), ["tenure"], {"tenure": 5.0}, ranges={"tenure": (0, 72)}
    )
    assert few.verdict == "inconclusive"
    # a row missing the categorical feature is not a usable row at its level
    rows = _contracts()
    two_year = [r for r in rows if r["contract"] == "two_year"]
    for r in two_year[:10]:
        r["contract"] = ""
    query = {"contract": "two_year", "tenure": 20.0}
    assert verify_extrapolation(rows, ["contract", "tenure"], query).verdict == "sound"
    two_year[10]["contract"] = ""
    short = verify_extrapolation(rows, ["contract", "tenure"], query)
    assert short.verdict == "inconclusive"


def test_supplied_range_keeps_its_feature_in_the_joint_check() -> None:
    # tenure 70 with charges 30 is inside each feature's range but far off their line
    rows = [
        {"tenure": str(t), "charges": str(20 + 1.3 * t + (2 if t % 2 else -2))}
        for t in range(72)
    ]
    query = {"tenure": 70.0, "charges": 30.0}
    alone = verify_extrapolation(rows, ["tenure", "charges"], query)
    ranged = verify_extrapolation(
        rows, ["tenure", "charges"], query, ranges={"tenure": (0, 71)}
    )
    assert alone.verdict == ranged.verdict == "unsound"
    assert ranged.effect == alone.effect
    assert "Mahalanobis" in (ranged.pivotal or "")


@pytest.mark.parametrize(
    "bounds", [(np.int64(0), np.int64(72)), (Decimal(0), Decimal(72))]
)
def test_range_bounds_accept_any_real_number(bounds: Any) -> None:
    rows = _contracts()
    plain = verify_extrapolation(
        rows, ["tenure"], {"tenure": 41.0}, ranges={"tenure": (0, 72)}
    )
    assert plain.verdict == "sound"
    other = verify_extrapolation(
        rows, ["tenure"], {"tenure": 41.0}, ranges={"tenure": bounds}
    )
    assert other == plain


def test_a_range_for_a_feature_not_queried_is_inconclusive() -> None:
    report = verify_extrapolation(
        _contracts(), ["tenure"], {"tenure": 80.0}, ranges={"tenur": (0, 100)}
    )
    assert report.verdict == "inconclusive"
    assert "'tenur'" in report.caveats[0]


@pytest.mark.parametrize("value", [None, [1, 2], float("nan"), True])
def test_invalid_query_value_is_inconclusive(value: Any) -> None:
    report = verify_extrapolation(_contracts(), ["tenure"], {"tenure": value})
    assert report.verdict == "inconclusive"
    assert "'tenure'" in report.caveats[0]


def test_empty_level_is_inconclusive() -> None:
    rows = [
        {"contract": ["a", "b", ""][i % 3], "tenure": str(i % 40)} for i in range(120)
    ]
    query = {"contract": "", "tenure": 20.0}
    report = verify_extrapolation(rows, ["contract", "tenure"], query)
    assert report.verdict == "inconclusive"
    assert "'contract'" in report.caveats[0]


def test_levels_are_accepted_as_a_set_or_an_array() -> None:
    def seen(levels: Any) -> VerificationReport:
        return verify_extrapolation(
            _contracts(),
            ["contract"],
            {"contract": "two_year"},
            ranges={"contract": levels},
        )

    assert seen(LEVELS).verdict == "sound"
    assert seen(set(LEVELS)) == seen(np.array(LEVELS)) == seen(LEVELS)


def test_a_supplied_range_holds_at_every_level() -> None:
    # two_year rows hold tenure 24..71: mean 47.5, variance 196. The 0.975 chi-square
    # bound on one feature is 5.02, so tenure 20 (D² 3.86) passes and 2 (D² 10.56) fails
    near = _at_two_year(20.0, ranges={"tenure": (0, 72)})
    assert near.verdict == "sound"
    assert near.effect == pytest.approx((20 - 47.5) ** 2 / 196)
    far = _at_two_year(2.0, ranges={"tenure": (0, 72)})
    assert far.verdict == "unsound"
    assert far.effect == pytest.approx((2 - 47.5) ** 2 / 196)


def test_proportional_hazards_sound() -> None:
    # group t has uniformly higher hazard -> curves separate but never cross
    rng = random.Random(3)
    rows = []
    for _ in range(N):
        g = rng.choice(["c", "t"])
        rate = 0.05 if g == "c" else 0.12
        t = rng.expovariate(rate)
        rows.append({"time": round(min(t, 60), 3), "event": 1 if t < 60 else 0, "g": g})
    assert (
        verify_proportional_hazards(_rows(rows), "time", "event", "g").verdict
        == "sound"
    )


def test_crossing_hazards_unsound() -> None:
    # control dies fast early then plateaus; treatment steady -> curves cross
    rng = random.Random(4)
    rows = []
    for _ in range(N):
        g = rng.choice(["c", "t"])
        if g == "c":
            t = (
                rng.expovariate(0.4)
                if rng.random() < 0.5
                else 50 + rng.expovariate(0.02)
            )
        else:
            t = rng.uniform(5, 40)
        rows.append({"time": round(min(t, 60), 3), "event": 1 if t < 60 else 0, "g": g})
    report = verify_proportional_hazards(_rows(rows), "time", "event", "g")
    assert report.verdict == "unsound"
