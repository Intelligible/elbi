# Replay a saved Apache Ossie metric with ELBI

An Apache Ossie model defines revenue. A saved metric query names it. Dosi compiles
the query against the model, DuckDB runs it on the orders, and ELBI serves the result
over MCP with the data and model tracked as separate inputs.

[`revenue.query.json`](fixtures/revenue.query.json) is the payload for a
[Layer 3 wide-table query](https://github.com/apache/ossie/blob/main/core-spec/wide_table_semantics.md#37-json-query-representation).
It requests one model-scoped metric with no grouping or filter. The payload is
the query that would go inside a verified-query record. The record's schema and
what makes a result verified are still being discussed in
[Apache Ossie discussion #82](https://github.com/apache/ossie/discussions/82).

## Run with published packages

Download [`standalone.py`](standalone.py) and run it with [uv](https://docs.astral.sh/uv/):

```sh
uv run standalone.py
```

The script includes the sample model and data and declares its Python version
and package versions. You can also pass a raw GitHub URL for the script to
`uv run`. Use a URL with a full commit hash when sharing a reproducible run.

## Run from the ELBI checkout

To try the editable fixtures with the local workspace packages, run from the
repository root with Python 3.12:

```sh
uv run --python 3.12 --with dosi-engine==0.2.5 python examples/05_ossie_replay/demo.py
```

## Expected output

Both commands use a fresh temporary project and open a fresh MCP session and
server for each call:

| Change | Revenue | Previous revenue reported | Expected behavior |
| --- | ---: | ---: | --- |
| First call | 145 | | Compute and save the result |
| New MCP session with identical inputs | 145 | | Reuse the saved result |
| Update one order amount | 155 | 145 | Report that `orders` changed |
| Exclude refunds in the Ossie definition | 115 | 155 | Report that `ossie_model` changed |

The example checks that `revenue.query.json` stays byte-for-byte identical. A review of an
answer applies to the order data and metric definition used to compute it. The same query
can still run when either input changes, and MCP reports when the answer differs.

The derivation reads the model as a versioned file and passes it to Dosi. This lets it
evaluate the refund rule's `CASE` expression, which is outside ELBI's native metric
import subset. The example uses synthetic orders and runs locally without a model
provider account.
