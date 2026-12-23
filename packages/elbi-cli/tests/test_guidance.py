"""Tests for the analysis-guidance instructions surfaced over MCP."""

from __future__ import annotations

import asyncio
import socket
import subprocess
import sys
import time
from pathlib import Path

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from elbi_cli.guidance import (
    ANALYSIS_GUIDANCE,
    SAVED_WORK_GUIDANCE,
    compose_instructions,
)


def test_default_guidance_is_question_agnostic_and_substantive() -> None:
    # It encodes general analytical discipline, not a per-question-type recipe.
    for phrase in (
        "careful data scientist",
        "confounders",
        "association from causation",
        "uncertainty",
        "author",
    ):
        assert phrase in ANALYSIS_GUIDANCE


# Claude Code gave the model the first 4,096 characters of a server's instructions, its
# own truncation notice included, when measured (benchmark/agent_adoption/README.md).
_CLIENT_LIMIT = 4000


def test_saving_and_reusing_comes_first() -> None:
    out = compose_instructions(None)
    assert out.startswith(SAVED_WORK_GUIDANCE)
    assert "search_derivations" in SAVED_WORK_GUIDANCE
    assert "propose_derivation" in SAVED_WORK_GUIDANCE
    assert out.endswith(ANALYSIS_GUIDANCE)


def test_project_context_survives_a_client_that_cuts_the_end() -> None:
    context = "We model retail sales; revenue is in USD."
    out = compose_instructions(context)
    assert context in out[:_CLIENT_LIMIT]
    assert ANALYSIS_GUIDANCE in out


def test_a_running_server_sends_them_within_the_limit(tmp_path: Path) -> None:
    """What `elbi mcp` puts on the wire, cut where Claude Code cuts it."""
    context = "The fiscal year starts in February."
    (tmp_path / "derivations").mkdir()
    (tmp_path / "elbi.yaml").write_text(
        "project: limits\nderivations_dir: derivations\nsearch: lexical\n"
        f"ai_context: {context}\n"
    )
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [sys.executable, "-c", "from elbi_cli.app import app; app()"]
    log = tmp_path / "server.log"

    async def instructions() -> str:
        url = f"http://127.0.0.1:{port}/mcp"
        async with (
            streamable_http_client(url) as (read, write),
            ClientSession(read, write) as client,
        ):
            return (await client.initialize()).instructions or ""

    with log.open("w") as out:
        server = subprocess.Popen(
            [*command, "mcp", "--port", str(port)], cwd=tmp_path, stdout=out, stderr=out
        )
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), 1).close()
                break
            except OSError:
                assert server.poll() is None, log.read_text()
                assert time.monotonic() < deadline, log.read_text()
                time.sleep(0.1)
        sent = asyncio.run(instructions())
    finally:
        server.terminate()
        server.wait(10)

    assert len(sent) > _CLIENT_LIMIT, "nothing is cut, so this test checks nothing"
    visible = sent[:_CLIENT_LIMIT]
    assert SAVED_WORK_GUIDANCE in visible
    assert context in visible
