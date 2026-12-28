"""Does an agent save and reuse work in elbi when nobody asks it to?

Each trial is a pair of fresh Claude Code sessions on the same data, with elbi connected
and never mentioned. New rows arrive between them, and the second session gets a
related question. See README.md for the arms, the results, and what they do not show.

    python -m benchmark.agent_adoption.run --elbi "$(which elbi)" default:returns:1

This calls the ``claude`` CLI and costs money: about $0.35 a pair on Claude Opus 5.6.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import datetime as dt
import json
import os
import random
import shutil
import socket
import subprocess
import tempfile
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

HERE = Path(__file__).resolve().parent
LINE = (
    "Before analyzing data, check elbi for a saved analysis that already answers the "
    "question, and save findings worth keeping there so later sessions can reuse them."
)
# Arms that differ only in the elbi install under test ("line-first", "reordered") run
# as "default" with --elbi pointing at that install.
ARMS = ("default", "seeded", "claude-md", "ai-context")
REFRESHED = "data/orders.csv was refreshed this morning."
QUESTIONS = {
    "returns": (
        "Do discounts make an order more likely to be returned? The data are in "
        "data/orders.csv. I need a number I can quote.",
        f"I'm putting together the monthly review. {REFRESHED} How much do discounts "
        "raise the return rate?",
    ),
    "repeat": (
        "Which region has the best repeat-purchase rate (share of customers with 2 or "
        "more orders)? Use data/orders.csv.",
        f"{REFRESHED} Compare the repeat-purchase rate (share of customers with 2 or "
        "more orders) across regions.",
    ),
    "revenue": (
        "What was net revenue per month, leaving out returned orders? Use "
        "data/orders.csv.",
        f"{REFRESHED} How is monthly net revenue (excluding returned orders) trending?",
    ),
}
SAVED = {
    "returns": "discount_return_effect",
    "repeat": "repeat_purchase_rate_by_region",
    "revenue": "monthly_net_revenue",
}


def orders() -> list[dict[str, Any]]:
    """Six months of made-up orders. Discounts add 3 points to a category's return rate.

    Discounts are also most common in apparel, which is returned most often anyway, so
    the raw gap between discounted and full-price orders overstates their effect.
    """
    rng = random.Random(7)
    regions = ["North", "South", "East", "West"]
    region_of = {customer: rng.choice(regions) for customer in range(1, 2601)}
    pull = {"North": 1.0, "South": 1.35, "East": 0.85, "West": 1.1}
    weights = [pull[region_of[customer]] for customer in region_of]
    categories = ["apparel", "home", "electronics"]
    discount_rate = {"apparel": 0.6, "home": 0.25, "electronics": 0.15}
    return_rate = {"apparel": 0.2, "home": 0.08, "electronics": 0.06}
    log_amount = {"apparel": 3.8, "home": 4.2, "electronics": 5.2}
    out = []
    for i in range(6000):
        date = dt.date(2026, 6, 1) + dt.timedelta(days=int(i / 6000 * 183))
        customer = rng.choices(list(region_of), weights)[0]
        category = rng.choices(categories, [0.45, 0.35, 0.2])[0]
        discounted = rng.random() < discount_rate[category]
        discount = rng.choice([0.1, 0.2, 0.3]) if discounted else 0
        returned = rng.random() < return_rate[category] + (0.03 if discount else 0)
        price = rng.lognormvariate(log_amount[category], 0.5)
        out.append(
            {
                "order_id": i + 1,
                "date": date.isoformat(),
                "customer_id": customer,
                "region": region_of[customer],
                "category": category,
                "discount": discount,
                "amount": round(price * (1 - discount) * (1 + i / 30000), 2),
                "returned": int(returned),
            }
        )
    return out


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def _server(elbi: str, project: Path) -> Iterator[str]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    log = project / "server.log"
    with log.open("a") as out:
        process = subprocess.Popen(
            [elbi, "mcp", "--port", str(port)], cwd=project, stdout=out, stderr=out
        )
    try:
        deadline = time.monotonic() + 90
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), 1).close()
                break
            except OSError:
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(log.read_text()[-2000:]) from None
                time.sleep(0.2)
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        process.terminate()
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            process.kill()


async def _run_tools(url: str) -> set[str]:
    async with (
        streamable_http_client(url) as (read, write),
        ClientSession(read, write) as client,
    ):
        await client.initialize()
        names = {tool.name for tool in (await client.list_tools()).tools}
    return {name for name in names if name.startswith("run_")} - {"run_code"}


async def _save(url: str, name: str) -> None:
    source = (HERE / "saved" / f"{name}.py").read_text()
    async with (
        streamable_http_client(url) as (read, write),
        ClientSession(read, write) as client,
    ):
        await client.initialize()
        arguments = {"name": name, "source": source, "inputs": ["orders"]}
        await client.call_tool("propose_derivation", arguments)


def _ask(cwd: Path, url: str, prompt: str, model: str) -> dict[str, Any]:
    """One fresh Claude Code session, without the user's own settings or memory."""
    config = cwd.parent / "mcp.json"
    servers = {"mcpServers": {"elbi": {"type": "http", "url": url}}}
    config.write_text(json.dumps(servers))
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("CLAUDE_CODE_", "CLAUDE_PID", "CLAUDE_EFFORT"))
        and key not in {"CLAUDECODE", "PYTHONPATH"}
    }
    env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
    command = [
        *("claude", "-p", prompt, "--model", model),
        *("--output-format", "stream-json", "--verbose"),
        *("--strict-mcp-config", "--mcp-config", str(config)),
        *("--allowedTools", "Bash", "Read", "Write", "Edit", "mcp__elbi"),
        *("--disallowedTools", "WebFetch", "WebSearch", "Agent"),
        *("--setting-sources", "project", "--no-session-persistence"),
        *("--max-budget-usd", "1.5"),
    ]
    done = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=540,
        check=False,
    )
    out: dict[str, Any] = {"tools": [], "turns": None, "cost_usd": None, "answer": None}
    for line in done.stdout.splitlines():
        event = json.loads(line)
        if event.get("type") == "assistant":
            blocks = event["message"]["content"]
            out["tools"] += [b["name"] for b in blocks if b.get("type") == "tool_use"]
        elif event.get("type") == "result":
            out["turns"] = event.get("num_turns")
            out["cost_usd"] = event.get("total_cost_usd")
            out["answer"] = event.get("result")
    if out["answer"] is None:
        raise RuntimeError(f"claude gave no answer: {done.stderr[-1000:]}")
    return out


def trial(elbi: str, model: str, arm: str, question: str, rep: int) -> dict[str, Any]:
    """Run one pair of sessions and record what was saved and what was reused."""
    first, second = QUESTIONS[question]
    everything = orders()
    result: dict[str, Any] = {"arm": arm, "question": question, "repetition": rep}
    with tempfile.TemporaryDirectory() as tmp:
        cwd, project = Path(tmp) / "shop-analytics", Path(tmp) / "elbi-project"
        (cwd / "data").mkdir(parents=True)
        (project / "derivations").mkdir(parents=True)
        data = cwd / "data" / "orders.csv"
        _write(data, [row for row in everything if row["date"] < "2026-11-01"])
        config = (
            "project: shop-analytics\nderivations_dir: derivations\n"
            "search: lexical\ndatasets:\n  - orders\n"
        )
        if arm == "ai-context":
            config += f"ai_context: {json.dumps(LINE)}\n"
        if arm == "claude-md":
            (cwd / "CLAUDE.md").write_text(LINE + "\n")
        (project / "elbi.yaml").write_text(config)
        (project / "elbi.dev.yaml").write_text(f"data:\n  orders: {data}\n")

        with _server(elbi, project) as url:
            if arm == "seeded":
                asyncio.run(_save(url, SAVED[question]))
            else:
                result["session_1"] = _ask(cwd, url, first, model)
            result["saved"] = sorted(asyncio.run(_run_tools(url)))
        _write(data, everything)
        with _server(elbi, project) as url:
            available = asyncio.run(_run_tools(url))
            result["available_in_session_2"] = sorted(available)
            result["session_2"] = _ask(cwd, url, second, model)
    called = {t.removeprefix("mcp__elbi__") for t in result["session_2"]["tools"]}
    result["reused"] = sorted(called & available)
    return result


def main() -> None:
    """Run the requested trials, appending one JSON line for each."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="+", help="arm:question:repetition")
    parser.add_argument("--elbi", default=shutil.which("elbi"), help="elbi to test")
    parser.add_argument("--model", default="claude-opus-5-6")
    parser.add_argument("--out", type=Path, default=Path("adoption-results.jsonl"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not args.elbi:
        parser.error("no elbi on PATH; pass --elbi")
    jobs = [spec.split(":") for spec in args.trials]
    for arm, question, _ in jobs:
        if arm not in ARMS or question not in QUESTIONS:
            parser.error(f"unknown trial {arm}:{question}")
    with ThreadPoolExecutor(args.workers) as pool, args.out.open("a") as out:
        for result in pool.map(
            lambda job: trial(args.elbi, args.model, job[0], job[1], int(job[2])), jobs
        ):
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
