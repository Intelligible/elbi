# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["elbi-cli>0.2.0"]
# ///
"""Check for yourself that elbi reuses a saved analysis and updates it with the data.

    uv run examples/03_stale_skill/demo.py

Runs against a temporary copy of this example, over MCP, the way an agent would. Every
step is checked, and the exit code is 0 only if all of them hold.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

HERE = Path(__file__).resolve().parent
NEW_DAY = "2026-08-07"  # TTD fell 21.9% on this day
TOOL = "run_cut_range"


@contextmanager
def session(project: Path) -> Iterator[str]:
    """A newly started elbi server on ``project``; yields its MCP URL."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    log = project / "server.log"
    # The elbi installed beside this Python, whatever else is on PATH.
    elbi = shutil.which("elbi", path=str(Path(sys.executable).parent))
    if elbi is None:
        sys.exit("elbi is not installed here. Run: uv run demo.py")
    with log.open("w") as out:
        server = subprocess.Popen(  # noqa: S603 - fixed command, no shell
            [elbi, "mcp", "--port", str(port)], cwd=project, stdout=out, stderr=out
        )
    try:
        deadline = time.monotonic() + 90
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), 1).close()
                break
            except OSError:
                if server.poll() is not None or time.monotonic() > deadline:
                    sys.exit(f"elbi mcp did not start:\n{log.read_text()[-2000:]}")
                time.sleep(0.2)
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        server.terminate()
        try:
            server.wait(10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def computed(project: Path) -> list[tuple[str, int]]:
    """Every result elbi has computed here: one is written each time, never on reuse."""
    results = (project / ".elbi" / "cache" / "ac").rglob("*.json")
    return sorted((str(path), path.stat().st_mtime_ns) for path in results)


async def _ask(url: str) -> tuple[dict[str, Any], float]:
    async with (
        streamable_http_client(url) as (read, write),
        ClientSession(read, write) as client,
    ):
        await client.initialize()
        started = time.perf_counter()
        result = await client.call_tool(TOOL, {})
        seconds = time.perf_counter() - started
    if result.is_error:
        sys.exit(f"{TOOL} failed: {result.content[0].text}")
    return json.loads(result.content[0].text), seconds


def ask(url: str) -> dict[str, Any]:
    """Call the saved analysis and show its answer and how long the call took."""
    answer, seconds = asyncio.run(_ask(url))
    low, high = answer["range_90"]
    print(
        f"  trim TTD {answer['trim_ttd']:.2%} (90% range {low:.2%} to {high:.2%})"
        f"   data through {answer['as_of']}   {seconds:.2f}s"
    )
    return answer


def main() -> int:
    """Run the three steps and report each check."""
    failures = []

    def check(label: str, passed: bool) -> None:
        print(f"  {'PASS' if passed else 'FAIL'}  {label}")
        if not passed:
            failures.append(label)

    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp) / "project"
        shutil.copytree(
            HERE, project, ignore=shutil.ignore_patterns(".elbi*", "__pycache__")
        )
        returns = project / "fixtures" / "returns.csv"
        lines = returns.read_text().splitlines(keepends=True)
        new_day = [line for line in lines if line.startswith(NEW_DAY)]
        returns.write_text("".join(ln for ln in lines if ln not in new_day))

        with session(project) as url:
            print("1. First session: how much TTD should the book trim?")
            first = ask(url)
            saved = computed(project)
            check("computed from the data and saved", len(saved) == 1)

        with session(project) as url:
            print("\n2. New session, new server process, same question")
            again = ask(url)
            check("the saved result, not recomputed", computed(project) == saved)
            check("the answer is the same", again == first)

            print("\n3. TTD falls 21.9%, the data update, and the agent asks again")
            with returns.open("a") as f:
                f.writelines(new_day)
            moved = ask(url)
            check("recomputed before answering", computed(project) != saved)
            check("the next call uses the new day", moved["as_of"] == NEW_DAY)
            check("the recommendation changed", moved["trim_ttd"] != first["trim_ttd"])

    print(
        "\n" + (f"FAILED: {', '.join(failures)}" if failures else "All checks passed.")
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
