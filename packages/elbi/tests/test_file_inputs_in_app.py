"""The app runs a file input from the project's own ``elbi.dev.yaml`` binding."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("deltalake")
pytest.importorskip("duckdb")

_MODEL_TEXT = """\
from elbi_core import Artifact, Context, File, derivation, serve


@derivation(inputs={"model": File("model")}, serve=serve.text())
def model_text(ctx: Context) -> Artifact:
    \"\"\"The model file's text.\"\"\"
    return Artifact.text(ctx.input("model").path.read_text())
"""


def test_the_app_runs_a_file_input_from_the_local_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STORAGE_URI", f"file://{tmp_path / 'warehouse'}")
    from elbi.serve import build

    project = tmp_path / "proj"
    (project / "derivations").mkdir(parents=True)
    (project / "model.txt").write_text("v1", encoding="utf-8")
    (project / "elbi.yaml").write_text("project: t\n", encoding="utf-8")
    (project / "elbi.dev.yaml").write_text("data:\n  model: ./model.txt\n")
    (project / "derivations" / "model_text.py").write_text(_MODEL_TEXT)

    with TestClient(build(project, with_mcp=False)) as http:
        detail = http.get("/api/derivations/model_text")
        assert detail.status_code == 200, detail.text
        assert detail.json()["rendered"] == "v1"

        graph = http.get("/api/lineage/graph").json()
        assert {
            "source": "file:model",
            "target": "derivation:model_text",
            "kind": "consumes",
        } in graph["edges"]
