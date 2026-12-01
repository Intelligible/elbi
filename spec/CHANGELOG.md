# Open Derivation Spec (ODS) Changelog

This changelog tracks the Open Derivation Spec (ODS) only. It is independent of the SDK and
CLI changelog at the repository root.

## 1.2 (unreleased)

Adds file and directory inputs.

- New input kind `file`, binding a file or directory the derivation reads as bytes
  (for example a trained model artifact). Such an input implies no `dependsOn` edge,
  and runners SHOULD version the derivation by the content of every file it covers.
  Backward compatible: existing input kinds are unaffected.

## Dashboard Spec 2.0 (elbi 0.2.0)

Makes the shared metric the one definition of a dashboard number. Breaking.

- A `metric` widget's `bind` MUST name a `metric`; a `derivation` binding, with the
  tile aggregating rows through `viz.field` / `viz.agg`, is invalid. The tile takes its
  value and display format from the metric, and MUST NOT set `groupBy` or `grain`.
- A metric binding's filter `value` MAY reference a dashboard variable as `$name`, so a
  metric tile follows the page's filters. A clause with no selection is dropped.
- Migration: a reader upgrades a stored 1.x manifest instead of rejecting it
  (`dashboard.md` §9). A `metric` tile bound to a derivation becomes a `text` note
  saying what it showed, and one slicing its metric becomes a `table`. To restore the
  number, define each tile's figure as a metric over the derivation it
  bound (`viz.agg` becomes the measure's `agg`, with `mean` spelled `average`;
  `viz.field` becomes its `column`), then bind the tile as `{"metric": name}`. A
  derivation `param` a tile passed becomes a metric `filter` or a dimension.
- A `text` widget MAY now `bind` a derivation that returns markdown, in place of its
  own `content`; it MUST have exactly one of the two. This makes a governed derivation
  the escape hatch for a bespoke visual. Backwards compatible: a `text` widget with
  `content` is unaffected.

## 1.1 (elbi 0.1.0)

Adds provenance and lifecycle, supporting agent-authored derivations.

- New optional `origin` field (`human` | `agent`, default `human`).
- New optional `status` field (`proposed` | `certified`, default `certified`).
- Runners MUST NOT serve a `proposed` derivation; `agent`-origin derivations
  SHOULD run under isolation. Defaults are backward compatible: a 1.0 manifest is
  a human-authored, certified derivation.
- New optional `maxCells` field on the `table` serve contract (default `2000`): a
  cell budget for the inline preview a runner returns to the model, so a large
  table is previewed inline with the full result offered out of band rather than
  dumped into the model's context. Backward compatible: omitting it keeps the
  default.
- Two new parameter types, `object` (a record of named values) and `array` (a
  list, whose element type is an optional `items`). Nesting is bounded to one
  level. They let a derivation take structured input, such as a feature record to
  score. Backward compatible: existing scalar params are unaffected.
- New input kind `semantic_model`, binding a governed semantic model (for example
  an Open Semantic Interchange document) so a derivation can compute over metric
  definitions rather than only over rows. Such an input implies no `dependsOn`
  edge, and runners SHOULD version the derivation by the document's content.
  Backward compatible: existing `dataset` and `derivation` inputs are unaffected.
- New serve contract format `components`: the artifact is served as a list of
  OpenReasoningComponents (ORC) components, each a self-contained natural-language
  statement about the data with optional structure/evidence/relations/provenance.
  A runner SHOULD stamp `provenance.derivation`/`provenance.derivation_version`
  onto every component it serves, so freshness is checkable against the same
  content-hash versioning the spec already uses.
  Backward compatible: existing formats are unaffected.

## 1.0 (elbi 0.1.0)

Initial specification.

- `Derivation` manifest with `specVersion`, `kind`, `name`, `description`,
  `inputs`, `dependsOn`, and `serve`.
- Input descriptors of kind `dataset` and `derivation`.
- Serve contract formats: `table`, `markdown`, `json`, `text`.
- Conformance fixtures under `tests/`.
