# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "dosi-engine==0.2.5",
#     "duckdb==1.5.6",
#     "elbi-cli==0.3.0",
#     "elbi-core[duckdb]==0.3.0",
#     "pyarrow==20.0.0",
# ]
# ///
"""Replay a saved Dosi revenue query over MCP with ELBI.

Run with: uv run standalone.py

The example uses synthetic orders in a temporary directory and needs no model
provider account. Dosi compiles the query and DuckDB executes it.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

from mcp.client import Client
from mcp.types import TextContent

from elbi_cli.mcp_server import build_server
from elbi_cli.project import load_project

REVENUE_DERIVATION = """\
import json

from dosi_engine import Engine

from elbi_core import (
    Artifact,
    Context,
    Dataset,
    File,
    derivation,
    query_datasets,
    serve,
)


@derivation(
    inputs={
        "orders": Dataset("orders"),
        "ossie_model": File("ossie_model"),
        "saved_query": File("saved_query"),
    },
    serve=serve.json(),
)
def revenue(ctx: Context) -> Artifact:
    \"\"\"Compute revenue using the current Apache Ossie model and orders.\"\"\"
    model = ctx.input("ossie_model").path.read_text(encoding="utf-8")
    query = json.loads(ctx.input("saved_query").path.read_text(encoding="utf-8"))
    compiled = Engine(model_text=model, mode="basic").compile(query, dialect="duckdb")
    result = query_datasets({"orders": ctx.input("orders").rows}, compiled["sql"])
    return Artifact.json(result.rows[0])
"""


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _create_project(project: Path) -> None:
    (project / "elbi.yaml").write_text(
        "project: ossie-replay\nsearch: lexical\ndatasets:\n  - orders\n",
        encoding="utf-8",
    )
    (project / "elbi.dev.yaml").write_text(
        "data:\n"
        "  orders: ./fixtures/orders.json\n"
        "  ossie_model: ./fixtures/sales.ossie.json\n"
        "  saved_query: ./fixtures/revenue.query.json\n",
        encoding="utf-8",
    )
    derivations = project / "derivations"
    derivations.mkdir()
    (derivations / "revenue.py").write_text(REVENUE_DERIVATION, encoding="utf-8")
    fixtures = project / "fixtures"
    fixtures.mkdir()
    _write_json(fixtures / "revenue.query.json", {"metrics": ["revenue"]})
    _write_json(
        fixtures / "orders.json",
        [
            {"amount": 100, "refunded": 0},
            {"amount": 5, "refunded": 0},
            {"amount": 40, "refunded": 1},
        ],
    )
    _write_json(
        fixtures / "sales.ossie.json",
        {
            "version": "0.3.0.dev0",
            "name": "sales",
            "datasets": [
                {
                    "name": "orders",
                    "source": "orders",
                    "fields": [
                        {
                            "name": "amount",
                            "expression": {"sql": "amount"},
                            "datatype": "Integer",
                        },
                        {
                            "name": "refunded",
                            "expression": {"sql": "refunded"},
                            "datatype": "Integer",
                        },
                    ],
                }
            ],
            "metrics": [
                {"name": "revenue", "expression": {"sql": "SUM(orders.amount)"}}
            ],
        },
    )


async def _check(
    project_dir: Path,
    label: str,
    expected: int,
    *,
    message_contains: str | None = None,
    previous: int | None = None,
) -> None:
    project = load_project(project_dir)
    server = build_server(project.registry, project.make_runner)
    async with Client(server) as client:
        result = await client.call_tool("run_revenue", {})
    texts = [part.text for part in result.content if isinstance(part, TextContent)]
    if result.is_error or not texts:
        raise RuntimeError(f"{label}: {texts}")
    answer = json.loads(texts[0])
    if answer != {"revenue": expected}:
        raise ValueError(f"{label}: expected revenue {expected}, got {answer}")
    freshness = json.loads(texts[1]) if len(texts) > 1 else {}
    message = freshness.get("message", "")
    if message_contains is None:
        if freshness:
            raise ValueError(f"{label}: expected a new answer, got {freshness}")
    elif message_contains not in message:
        raise ValueError(f"{label}: expected {message_contains!r}, got {freshness}")
    previous_text = freshness.get("previous_answer")
    expected_previous = None if previous is None else {"revenue": previous}
    previous_answer = None if previous_text is None else json.loads(previous_text)
    if previous_answer != expected_previous:
        raise ValueError(
            f"{label}: expected previous answer {expected_previous}, got {freshness}"
        )
    print(f"{label}: {answer['revenue']}", flush=True)
    if message:
        print(f"  {message}", flush=True)
    if previous_answer is not None:
        print(f"  Previous revenue: {previous_answer['revenue']}", flush=True)


async def replay(project: Path) -> None:
    """Check reuse and refresh in a fresh MCP session for each call."""
    query = project / "fixtures" / "revenue.query.json"
    saved_query = query.read_bytes()
    await _check(project, "First run", 145)
    await _check(project, "Fresh session", 145, message_contains="Saved result")

    orders = project / "fixtures" / "orders.json"
    rows = json.loads(orders.read_text(encoding="utf-8"))
    rows[1]["amount"] = 15
    _write_json(orders, rows)
    await _check(
        project,
        "Correct one order",
        155,
        message_contains="because orders changed.",
        previous=145,
    )

    model = project / "fixtures" / "sales.ossie.json"
    definition = json.loads(model.read_text(encoding="utf-8"))
    definition["metrics"][0]["expression"]["sql"] = (
        "SUM(CASE WHEN orders.refunded = 0 THEN orders.amount ELSE 0 END)"
    )
    _write_json(model, definition)
    await _check(
        project,
        "Exclude refunds in the model",
        115,
        message_contains="because ossie_model changed.",
        previous=155,
    )
    if query.read_bytes() != saved_query:
        raise ValueError("the saved metric query changed during replay")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="dosi-elbi-replay-") as directory:
        project = Path(directory)
        _create_project(project)
        asyncio.run(replay(project))
