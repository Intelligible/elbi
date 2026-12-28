A derivation's code version no longer changes when the server restarts. For many
derivations it depended on memory addresses or on Python's per-process hash order, so a
saved result was recomputed instead of reused. Editing a helper that is called only from
an inner function, lambda, or comprehension now changes the version too; before, the
earlier result kept being served. Every derivation defined in a project file recomputes
once after upgrading, unless it pins `code_version`.
