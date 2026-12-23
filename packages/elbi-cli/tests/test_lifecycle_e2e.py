"""A saved analysis through data changes, code changes and restarts, on real servers.

Each restart is a new process with its own hash seed and memory layout, which is what a
version that is only stable within one process gets wrong. The certificate has to follow
the result: present when the exact code and data it was issued for are being served.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

# `keep` is called only from a lambda inside the function, and the set constant has an
# order that varies by process: both once confused the code version.
_SOURCE = """\
LIMIT = 400

def keep(i):
    return i < LIMIT

def effect(ctx):
    rows = ctx.input("d").rows
    wanted = lambda i, r: keep(i) and set(r) >= {"x", "y"}
    return [r for i, r in enumerate(rows) if wanted(i, r)]
"""
# The same shape in a project file. Its version comes from the function and what it
# calls instead of the text of the source.
_PROJECT_FILE = """\
from elbi_core import Artifact, Dataset, derivation, serve

LIMIT = 400

def keep(i):
    return i < LIMIT

@derivation(inputs={"d": Dataset("d")}, serve=serve.json())
def kept(ctx):
    rows = ctx.input("d").rows
    wanted = lambda i, r: keep(i) and set(r) >= {"x", "y"}
    return Artifact.json({"rows": sum(1 for i, r in enumerate(rows) if wanted(i, r))})
"""
_RUN = "from elbi_cli.app import app; app()"


@contextmanager
def _server(project: Path, seed: int) -> Iterator[str]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    log = project / "server.log"
    with log.open("w") as out:
        server = subprocess.Popen(
            [sys.executable, "-c", _RUN, "mcp", "--port", str(port)],
            cwd=project,
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            stdout=out,
            stderr=out,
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
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        server.terminate()
        server.wait(10)


def _call(url: str, tool: str, args: dict[str, Any] | None = None) -> Any:
    async def go() -> Any:
        async with (
            streamable_http_client(url) as (read, write),
            ClientSession(read, write) as client,
        ):
            await client.initialize()
            result = await client.call_tool(tool, args or {})
        assert not result.is_error, result.content
        return result

    return asyncio.run(go())


def _computed(project: Path) -> list[tuple[str, int]]:
    """One entry per stored result, which changes only when something is computed."""
    stored = (project / ".elbi" / "cache" / "ac").rglob("*.json")
    return sorted((path.name, path.stat().st_mtime_ns) for path in stored)


def _served(url: str) -> tuple[int, str, Any]:
    """The row count, the state of the proof, and the certificate if there is one."""
    result = _call(url, "run_effect")
    content = result.structured_content
    # A `status` is there only when the output is not the one that was verified.
    # test_mcp_server.py covers what each one says.
    status = "changed" if "status" in content["verification"] else "valid"
    # The project's own analysis reads the same rows by the same rule.
    kept = json.loads(_call(url, "run_kept").content[0].text)["rows"]
    assert kept == content["row_count"]
    return kept, status, content.get("certificate")


def _linear(path: Path, rows: int, slope: float) -> None:
    rng = random.Random(1)
    xs = [rng.uniform(0, 10) for _ in range(rows)]
    lines = [f"{x},{slope * x + rng.gauss(0, 1)}\n" for x in xs]
    path.write_text("x,y\n" + "".join(lines), encoding="utf-8")


def test_result_and_certificate_stay_in_step(tmp_path: Path) -> None:
    module = tmp_path / "derivations" / "kept.py"
    module.parent.mkdir()
    module.write_text(_PROJECT_FILE)
    (tmp_path / "elbi.yaml").write_text(
        "project: lifecycle\nderivations_dir: derivations\nsearch: lexical\n"
        "datasets:\n  - d\n"
    )
    (tmp_path / "elbi.dev.yaml").write_text("data:\n  d: ./d.csv\n")
    data = tmp_path / "d.csv"
    _linear(data, 500, 2.0)
    original = data.read_bytes()

    with _server(tmp_path, seed=1) as url:
        proposal = {
            "name": "effect",
            "source": _SOURCE,
            "inputs": ["d"],
            "claim": {"x": "x", "y": "y"},
        }
        reply = _call(url, "propose_derivation", proposal).content[0].text
        assert "Verified sound" in reply, reply
        rows, status, issued = _served(url)
        assert (rows, status) == (400, "valid")
        assert issued is not None

    # Restarts with nothing changed: the stored result and certificate, no recompute.
    stored = _computed(tmp_path)
    for seed in (2, 3, 4):
        with _server(tmp_path, seed) as url:
            assert _served(url) == (400, "valid", issued)
        assert _computed(tmp_path) == stored

    # The data change under a running server, and stay changed over a restart.
    with _server(tmp_path, seed=5) as url:
        assert _served(url) == (400, "valid", issued)
        _linear(data, 50, -3.0)
        assert _served(url) == (50, "changed", None)
    with _server(tmp_path, seed=6) as url:
        assert _served(url) == (50, "changed", None)
        # The data go back, and the certificate is true again.
        data.write_bytes(original)
        assert _served(url) == (400, "valid", issued)

    # The code changes, in a helper reached only through the lambda.
    record = tmp_path / ".elbi" / "authored" / "effect.yaml"
    saved = record.read_text(encoding="utf-8")
    assert saved.count("LIMIT = 400") == 1
    record.write_text(saved.replace("LIMIT = 400", "LIMIT = 30"), encoding="utf-8")
    module.write_text(_PROJECT_FILE.replace("LIMIT = 400", "LIMIT = 30"))
    with _server(tmp_path, seed=7) as url:
        assert _served(url) == (30, "changed", None)
        # Code and data both changed.
        _linear(data, 20, -3.0)
        assert _served(url) == (20, "changed", None)

    # Everything goes back.
    record.write_text(saved, encoding="utf-8")
    module.write_text(_PROJECT_FILE)
    data.write_bytes(original)
    with _server(tmp_path, seed=8) as url:
        assert _served(url) == (400, "valid", issued)
