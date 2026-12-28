"""A changed answer arrives with the one it replaced, over MCP and across restarts."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from elbi_cli.mcp_server import build_server
from elbi_core import (
    Context,
    Dataset,
    Registry,
    Runner,
    cache,
    derivation,
    param,
    serve,
)
from elbi_core.cache import LocalCacheStore, derivation_tag
from elbi_core.config import DataBindings

SOUTH = "region,amount\nSouth,10\nNorth,5\n"
NORTH = "region,amount\nSouth,10\nNorth,50\n"  # the same number of rows


def _ask(
    base: Path,
    *,
    contract: Any = None,
    body: Any = None,
    policy: Any = None,
    args: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    upstream: Any = None,
) -> Any:
    """Ask once, from a new server over the same project, as a new session would."""
    registry = Registry()

    def top(ctx: Context) -> Any:
        if body is not None:
            return body(ctx)
        rows = [
            {"region": r["region"], "amount": int(r["amount"])}
            for r in ctx.input("o").rows
        ]
        return sorted(rows, key=lambda r: -r["amount"])

    inputs: dict[str, Any] = {"o": Dataset("orders")}
    if upstream is not None:
        inputs["clean"] = derivation(
            inputs={"o": Dataset("orders")}, registry=registry, name="clean"
        )(upstream)
    derivation(
        inputs=inputs,
        params=params or {},
        serve=contract or serve.table(),
        cache=policy or cache.auto(),
        registry=registry,
        name="top",
    )(top)
    server = build_server(
        registry,
        lambda: Runner(
            registry,
            bindings=DataBindings(bindings={"orders": "orders.csv"}),
            base_dir=base,
            store=LocalCacheStore(base / "cache"),
        ),
    )

    async def go() -> Any:
        async with Client(server) as client:
            return await client.call_tool("run_top", args or {})

    result = asyncio.run(go())
    assert not result.is_error, result.content
    return result


def _freshness(result: Any) -> dict[str, Any] | None:
    return (result.structured_content or {}).get("freshness")


def _data(base: Path, text: str) -> None:
    (base / "orders.csv").write_text(text, encoding="utf-8")


def test_a_first_answer_claims_nothing_about_earlier_ones(tmp_path: Path) -> None:
    _data(tmp_path, SOUTH)
    result = _ask(tmp_path)
    assert result.structured_content["rows"][0]["region"] == "South"
    assert _freshness(result) is None


def test_an_unchanged_answer_says_it_was_reused(tmp_path: Path) -> None:
    _data(tmp_path, SOUTH)
    _ask(tmp_path)
    fresh = _freshness(_ask(tmp_path))
    assert fresh is not None
    assert "have not changed" in fresh["message"]
    assert "previous_answer" not in fresh


def test_a_changed_answer_carries_the_one_it_replaced(tmp_path: Path) -> None:
    _data(tmp_path, SOUTH)
    _ask(tmp_path)
    _data(tmp_path, NORTH)
    result = _ask(tmp_path)
    assert result.structured_content["rows"][0] == {"region": "North", "amount": 50}
    fresh = _freshness(result)
    assert fresh is not None
    assert "orders changed" in fresh["message"]
    assert "have not changed" not in fresh["message"]
    assert fresh["previous_answer"][0] == {"region": "South", "amount": 10}
    # It leads, so a client that cuts long results from the end still shows it.
    assert next(iter(result.structured_content)) == "freshness"
    # And a client that shows only text has it too, beside the untouched answer.
    assert json.loads(result.content[1].text) == fresh


def test_a_later_session_is_still_told(tmp_path: Path) -> None:
    _data(tmp_path, SOUTH)
    _ask(tmp_path)
    _data(tmp_path, NORTH)
    _ask(tmp_path)
    fresh = _freshness(_ask(tmp_path))
    assert fresh is not None
    assert "have not changed" in fresh["message"]
    assert fresh["previous_answer"][0]["region"] == "South"


def test_data_put_back_reports_the_answer_in_between(tmp_path: Path) -> None:
    for data in (SOUTH, NORTH, SOUTH):
        _data(tmp_path, data)
        result = _ask(tmp_path)
    assert result.structured_content["rows"][0]["region"] == "South"
    fresh = _freshness(result)
    assert fresh is not None
    assert fresh["previous_answer"][0]["region"] == "North"


def test_new_data_with_the_same_answer_says_so(tmp_path: Path) -> None:
    _data(tmp_path, SOUTH)
    _ask(tmp_path)
    _data(tmp_path, SOUTH.replace("\n", "\r\n"))
    fresh = _freshness(_ask(tmp_path))
    assert fresh is not None
    assert "the same as before orders changed" in fresh["message"]
    assert "previous_answer" not in fresh


def test_an_edited_analysis_does_not_repeat_what_it_used_to_show(
    tmp_path: Path,
) -> None:
    _data(tmp_path, SOUTH)
    _ask(
        tmp_path,
        body=lambda ctx: [{"secret": r["amount"]} for r in ctx.input("o").rows],
    )
    _data(tmp_path, NORTH)
    result = _ask(tmp_path, body=lambda ctx: [{"rows": len(ctx.input("o").rows)}])
    assert "secret" not in result.model_dump_json()
    assert _freshness(result) is None


def test_an_edited_upstream_analysis_is_not_repeated_either(tmp_path: Path) -> None:
    def body(ctx: Context) -> Any:
        return ctx.input("clean").value

    _data(tmp_path, SOUTH)
    _ask(
        tmp_path,
        body=body,
        upstream=lambda ctx: [{"secret": r["amount"]} for r in ctx.input("o").rows],
    )
    result = _ask(
        tmp_path,
        body=body,
        upstream=lambda ctx: [{"rows": len(ctx.input("o").rows)}],
    )
    assert "secret" not in result.model_dump_json()
    assert _freshness(result) is None


def test_a_change_from_over_a_week_ago_is_no_longer_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _data(tmp_path, SOUTH)
    _ask(tmp_path)
    _data(tmp_path, NORTH)
    _ask(tmp_path)
    later = time.time() + 8 * 24 * 3600
    monkeypatch.setattr(time, "time", lambda: later)
    fresh = _freshness(_ask(tmp_path))
    assert fresh is not None
    assert "have not changed" in fresh["message"]
    assert "previous_answer" not in fresh


def test_a_column_the_contract_hides_stays_hidden(tmp_path: Path) -> None:
    contract = serve.table(columns=["region"])
    _data(tmp_path, SOUTH)
    _ask(tmp_path, contract=contract)
    _data(tmp_path, NORTH)
    fresh = _freshness(_ask(tmp_path, contract=contract))
    assert fresh is not None
    assert fresh["previous_answer"] == [{"region": "South"}, {"region": "North"}]


def test_a_text_answer_is_not_displaced(tmp_path: Path) -> None:
    """Structured content with only the note would be shown instead of the answer."""

    def body(ctx: Context) -> str:
        return "total " + str(sum(int(r["amount"]) for r in ctx.input("o").rows))

    _data(tmp_path, SOUTH)
    _ask(tmp_path, contract=serve.markdown(), body=body)
    _data(tmp_path, NORTH)
    result = _ask(tmp_path, contract=serve.markdown(), body=body)
    assert result.structured_content is None
    assert result.content[0].text == "total 60"
    assert json.loads(result.content[1].text)["previous_answer"] == "total 15"


def test_a_long_previous_answer_is_cut_and_says_so(tmp_path: Path) -> None:
    lines = [f"r{i},{i}\n" for i in range(30)]
    _data(tmp_path, "region,amount\n" + "".join(lines))
    _ask(tmp_path)
    _data(tmp_path, NORTH)
    fresh = _freshness(_ask(tmp_path))
    assert fresh is not None
    assert len(fresh["previous_answer"]) == 20
    assert fresh["previous_answer_note"] == "First 20 of 30 rows."


def test_a_wide_previous_answer_is_cut_to_the_contracts_cell_budget(
    tmp_path: Path,
) -> None:
    contract = serve.table(max_cells=10)
    lines = [f"r{i},{i}\n" for i in range(30)]
    _data(tmp_path, "region,amount\n" + "".join(lines))
    _ask(tmp_path, contract=contract)
    _data(tmp_path, NORTH)
    fresh = _freshness(_ask(tmp_path, contract=contract))
    assert fresh is not None
    assert len(fresh["previous_answer"]) == 5
    assert fresh["previous_answer_note"] == "First 5 of 30 rows."


def test_each_set_of_params_has_its_own_previous_answer(tmp_path: Path) -> None:
    def body(ctx: Context) -> Any:
        return [r for r in ctx.input("o").rows if r["region"] == ctx.param("which")]

    def ask(which: str) -> dict[str, Any] | None:
        params = {"which": param.string()}
        return _freshness(
            _ask(tmp_path, body=body, params=params, args={"which": which})
        )

    _data(tmp_path, SOUTH)
    assert ask("South") is None
    assert ask("North") is None
    _data(tmp_path, NORTH)
    north, south = ask("North"), ask("South")
    assert north is not None and south is not None
    assert north["previous_answer"] == [{"region": "North", "amount": "5"}]
    assert "the same as before" in south["message"]


def test_nothing_is_claimed_when_caching_is_off(tmp_path: Path) -> None:
    for data in (SOUTH, NORTH):
        _data(tmp_path, data)
        assert _freshness(_ask(tmp_path, policy=cache.never())) is None


@pytest.mark.parametrize("damage", ["deleted", "unreadable", "evicted"])
def test_a_lost_history_never_costs_the_answer(tmp_path: Path, damage: str) -> None:
    _data(tmp_path, SOUTH)
    _ask(tmp_path)
    store = LocalCacheStore(tmp_path / "cache")
    if damage == "deleted":
        assert store.invalidate_tag(derivation_tag("top")) == 1
        assert not list((tmp_path / "cache" / "answers").iterdir())
    elif damage == "unreadable":
        for path in (tmp_path / "cache" / "answers").iterdir():
            path.write_text("{", encoding="utf-8")
    else:
        store.evict_older_than(-1)
        assert not list((tmp_path / "cache" / "answers").iterdir())
    _data(tmp_path, NORTH)
    result = _ask(tmp_path)
    assert result.structured_content["rows"][0]["region"] == "North"
    assert _freshness(result) is None
