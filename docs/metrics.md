# Metrics: a verified semantic layer

A metric is a business number defined once ("revenue", "active users", "conversion
rate") so every dashboard, chat answer, and agent reads the *same* figure. Any semantic
layer gives you that much. Elbi adds the part no other one has: the number is **verified**, not merely consistent. A metric aggregates a
[certified derivation](authoring.md), so what it reports has already passed the oracle.

The vocabulary is the industry one (dbt MetricFlow, [OSI](https://open-semantic-interchange.org/)):
a metric names a **measure** (an aggregation) over a source, the **dimensions** it may be
sliced by, and an optional **time grain**. Because the source is a certified derivation,
already joined and verified, there are no warehouse joins or relationships to configure.

## Defining a metric

A **simple** metric aggregates one column of its source:

```json
{
  "name": "revenue",
  "type": "simple",
  "source": "orders",
  "measure": { "agg": "sum", "column": "amount" },
  "dimensions": ["region", "channel"],
  "timeDimension": { "column": "ordered_at", "grain": "month" }
}
```

`source` must be a **certified** derivation; a metric will not serve numbers from an
unverified one. Aggregations are `sum`, `average`, `count`, `count_non_null`,
`count_distinct`, `min`, `max`, and `median`. `count` counts rows, including in
existing definitions that specify a column. Use `count_non_null` with a column to
count its non-null values. In the metric form, selecting count and entering a
column creates a `count_non_null` measure. A **ratio** metric divides one metric
by another:

```json
{
  "name": "conversion_rate",
  "type": "ratio",
  "numerator": "conversions",
  "denominator": "sessions",
  "dimensions": ["channel"]
}
```

The set is validated against the open
[Metric Spec](https://github.com/Intelligible/elbi/blob/main/spec/metric.schema.json): a metric
can only be sliced by a dimension it declares, so a query can never group by a column the
definition did not sanction.

## Querying a metric

Ask for a metric by the dimensions you want and, for a time dimension, the grain:

```
POST /api/metrics/revenue/query
{ "group_by": ["region"], "grain": "month",
  "filters": [{ "column": "channel", "op": "eq", "value": "web" }] }
```

Resolution compiles the definition to one `GROUP BY` and runs it through the same DuckDB
engine the [SQL workbench](explore.md) uses, over the source derivation's certified rows.
Filter values are bound as parameters, never interpolated, so a query is not an injection
surface. The result is the metric per group, verified by construction, because the rows
it aggregates were.

In the web app, the **Metrics** page lists your metrics (with each source's certification
state), defines new ones, and queries a metric by toggling its dimensions and grain, with
the result shown as a table and a chart.

## Interchange with OSI

Metrics import from and export to the [Open Semantic Interchange](https://open-semantic-interchange.org/)
standard (Apache-2.0, 2026), so a definition moves between elbi and any OSI-aware
tool. Export emits a standard OSI semantic model (datasets with dimension fields, metrics
as aggregation expressions) and also carries the exact elbi definition in a
vendor extension, so a round-trip is lossless while staying readable to other tools:

```
GET  /api/metrics/osi          # export the set as an OSI document
POST /api/metrics/osi          # import an OSI document
```

Import accepts released OSI `0.1.1` and the bundled [Apache Ossie `0.3.0.dev0`
schema snapshot](https://github.com/apache/ossie/blob/409d704ec12ab7033cb91907fe27ec0243ca7e87/core-spec/ossie-schema.json).
Export writes OSI `0.1.1` and a model produced by elbi restores exactly.

Draft imports support simple aggregations over one dataset's declared logical fields,
such as `SUM(orders.amount)` for a model-scoped metric or `SUM(amount)` for an orders
dataset metric. Put `COUNT(*)` in the dataset's `metrics` list so its row source is
explicit. Metric names must be unique across all scopes in the imported document.
ELBI stores them in a single catalog namespace.
`COUNT(column)` imports as `count_non_null`.

Each dataset maps to a certified source derivation with the same name by default.
For a different name, include `source_for` beside `document` in the import request,
for example `"source_for": {"orders": "certified_orders"}`. The derivation supplies
the logical fields, including the results of any Ossie field expressions. Use an Ossie
query engine for metric expressions involving joins, `AGG` composition, raw source
columns (`source.column`), or other SQL beyond a simple aggregate.
ELBI uses the first field identified as temporal by Ossie for the metric's time
axis. Keep source column names distinct under ASCII case-insensitive comparison
so DuckDB can identify the intended field.

Importing *converts* a document into metrics. To keep it as a governed dependency
instead, bind it as a
[semantic-model input](derivations.md#semantic-model-inputs) to a derivation, so the
document's content versions the results and the model appears in lineage. Semantic-model
inputs use the same metric importer. To replay a richer expression, use a file input
and pass the model to a query engine as shown in the
[Ossie replay example](https://github.com/Intelligible/elbi/tree/main/examples/05_ossie_replay).

## Where this fits

A metric is not a new kind of artifact; it is a thin, governed layer *over* derivations.
That is the deliberate design: elbi does not reimplement a metrics engine (the
`GROUP BY` is trivial when the source is a pre-joined certified table), and it does not
compete with the OSI standard; it speaks it. What it contributes is the one thing a
semantic layer otherwise lacks: every number it serves has been verified.
