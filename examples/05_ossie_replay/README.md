# Replay a saved Apache Ossie metric with ELBI

An Apache Ossie model defines revenue. A saved metric query names it. Dosi compiles
the query against the model, DuckDB runs it on the orders, and ELBI serves the result
over MCP with the data and model tracked as separate inputs.

Run from the ELBI repository root with Python 3.12:

```sh
uv run --python 3.12 --with dosi-engine==0.2.5 python examples/05_ossie_replay/demo.py
```

The demo uses a fresh temporary project and opens a fresh MCP session and server
for each call. It checks these four cases:

| Change | Revenue | Expected behavior |
| --- | ---: | --- |
| First call | 145 | Compute and save the result |
| New MCP session with identical inputs | 145 | Reuse the saved result |
| Update one order amount | 155 | Report that orders changed |
| Exclude refunds in the Ossie definition | 115 | Report that the model changed |

`revenue.query.json` stays identical throughout. The demo uses synthetic orders and
runs locally without a model provider account. Dosi is used by this example only.
