"""Serve a saved Apache Ossie metric query against versioned inputs."""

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
    """Compute revenue using the current Apache Ossie model and orders."""
    model_text = ctx.input("ossie_model").path.read_text(encoding="utf-8")
    query = json.loads(ctx.input("saved_query").path.read_text(encoding="utf-8"))
    sql = Engine(model_text=model_text, mode="basic").compile(query, dialect="duckdb")
    result = query_datasets({"orders": ctx.input("orders").rows}, sql["sql"])
    return Artifact.json(result.rows[0])
