"""Check an Ossie metric's reuse and refresh over MCP."""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from pathlib import Path

from mcp.client import Client
from mcp.types import TextContent

from elbi_cli.mcp_server import build_server
from elbi_cli.project import load_project

HERE = Path(__file__).resolve().parent


async def _check(
    project_dir: Path, label: str, expected: int, message_contains: str = ""
) -> None:
    project = load_project(project_dir)
    server = build_server(project.registry, project.make_runner)
    async with Client(server) as client:
        result = await client.call_tool("run_revenue", {})
    texts = [part.text for part in result.content if isinstance(part, TextContent)]
    if result.is_error:
        raise RuntimeError(texts)
    answer = json.loads(texts[0])
    message = json.loads(texts[1])["message"] if len(texts) > 1 else ""
    if answer != {"revenue": expected} or message_contains not in message:
        raise ValueError(
            f"{label}: expected {expected} and {message_contains!r}, got {texts}"
        )
    print(f"{label}: {answer['revenue']}", flush=True)
    if message:
        print(f"  {message}", flush=True)


async def _replay(project: Path) -> None:
    await _check(project, "First run", 145)
    await _check(project, "Fresh session", 145, "Saved result")

    orders = project / "fixtures" / "orders.json"
    rows = json.loads(orders.read_text(encoding="utf-8"))
    rows[1]["amount"] = 15
    orders.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    await _check(project, "Correct one order", 155, "because orders changed")

    model = project / "fixtures" / "sales.ossie.json"
    document = json.loads(model.read_text(encoding="utf-8"))
    document["metrics"][0]["expression"]["sql"] = (
        "SUM(CASE WHEN orders.refunded = 0 THEN orders.amount ELSE 0 END)"
    )
    model.write_text(json.dumps(document, indent=2), encoding="utf-8")
    await _check(
        project, "Exclude refunds in the model", 115, "because ossie_model changed"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp) / "project"
        shutil.copytree(
            HERE, project, ignore=shutil.ignore_patterns(".elbi", "__pycache__")
        )
        asyncio.run(_replay(project))
