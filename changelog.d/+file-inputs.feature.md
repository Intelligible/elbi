Derivations can now read a file or a directory, such as a trained model, as an input:
declare it with `File("name")` and bind the name to a path in `elbi.dev.yaml`. The
input's content versions the derivation, so changing the file recomputes the result
and leaving it alone is a cache hit, and `elbi validate` checks that the bound path
exists. File inputs run in `elbi test`, `elbi mcp`, `elbi serve` and `elbi run`, from
the path bound on the machine running them; notebook previews skip them. Only project
code can declare a file input, and an agent over MCP cannot read one as a dataset
unless `elbi.yaml` also lists the name under `datasets:`.
