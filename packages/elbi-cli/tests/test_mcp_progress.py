"""A slow tool call keeps telling the client that it is still running."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
from mcp import Client

from elbi_cli import mcp_server
from elbi_cli.mcp_server import build_server
from elbi_core import Context, Registry, Runner, derivation, serve
from elbi_core.errors import DerivationError


def _call(seconds: float, progress: Any, *, fail: bool = False) -> Any:
    registry = Registry()

    @derivation(serve=serve.table(), registry=registry)
    def slow(ctx: Context) -> list[dict[str, int]]:
        time.sleep(seconds)
        if fail:
            raise DerivationError("no such column")
        return [{"a": 1}]

    server = build_server(registry, lambda: Runner(registry))

    async def go() -> Any:
        async with Client(server) as client:
            return await client.call_tool("run_slow", {}, progress_callback=progress)

    return asyncio.run(go())


@pytest.fixture(autouse=True)
def _often(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_server, "_PROGRESS_SECONDS", 0.05)


def test_a_slow_call_reports_progress_until_it_answers() -> None:
    seen: list[float] = []

    async def progress(done: float, total: float | None, message: str | None) -> None:
        assert message is not None
        assert "Still working" in message
        seen.append(done)

    result = _call(0.5, progress)
    assert result.structured_content["rows"] == [{"a": 1}]
    assert len(seen) >= 2
    assert seen == sorted(set(seen))


def test_a_client_that_asked_for_no_progress_still_gets_its_answer() -> None:
    assert _call(0.2, None).structured_content["rows"] == [{"a": 1}]


def test_a_progress_report_that_fails_does_not_cost_the_answer() -> None:
    async def broken(done: float, total: float | None, message: str | None) -> None:
        raise RuntimeError("client went away")

    assert _call(0.3, broken).structured_content["rows"] == [{"a": 1}]


def test_a_slow_call_that_fails_still_reports_its_error() -> None:
    async def progress(done: float, total: float | None, message: str | None) -> None:
        return None

    result = _call(0.2, progress, fail=True)
    assert result.is_error
    assert "no such column" in result.model_dump_json()
