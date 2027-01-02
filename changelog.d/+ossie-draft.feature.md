ELBI can import simple single-dataset metrics from flat Apache Ossie `0.3.0.dev0`
models using a bundled schema snapshot. OSI `0.1.1` import and export remain
available. Imported SQL `COUNT(column)` uses the new `count_non_null` measure.
Existing `count` measures continue to count rows.
