"""The app runs a file input from the project's own ``elbi.dev.yaml`` binding."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("deltalake")
pytest.importorskip("duckdb")

_TEXT_DERIVATION = """\
from elbi_core import Artifact, Context, File, derivation, serve


@derivation(inputs={{"f": File("{name}")}}, serve=serve.text())
def {name}_text(ctx: Context) -> Artifact:
    \"\"\"The bound file's text.\"\"\"
    return Artifact.text(ctx.input("f").path.read_text())
"""


def _project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("STORAGE_URI", f"file://{tmp_path / 'warehouse'}")
    project = tmp_path / "proj"
    (project / "derivations").mkdir(parents=True)
    (project / "model.txt").write_text("v1", encoding="utf-8")
    (project / "elbi.yaml").write_text("project: t\n", encoding="utf-8")
    (project / "elbi.dev.yaml").write_text("data:\n  model: ./model.txt\n")
    (project / "derivations" / "model_text.py").write_text(
        _TEXT_DERIVATION.format(name="model")
    )
    return project


def test_the_app_runs_a_file_input_from_the_local_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from elbi.serve import build

    with TestClient(build(_project(tmp_path, monkeypatch), with_mcp=False)) as http:
        detail = http.get("/api/derivations/model_text")
        assert detail.status_code == 200, detail.text
        assert detail.json()["rendered"] == "v1"

        graph = http.get("/api/lineage/graph").json()
        assert {
            "source": "file:model",
            "target": "derivation:model_text",
            "kind": "consumes",
        } in graph["edges"]


def test_a_reload_picks_up_a_new_file_input_and_its_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from elbi.serve import build

    project = _project(tmp_path, monkeypatch)
    app = build(project, with_mcp=False)
    with TestClient(app) as http:
        # What a pulled commit adds: a derivation over a new file, and its binding.
        (project / "weights.txt").write_text("w1", encoding="utf-8")
        (project / "derivations" / "weights_text.py").write_text(
            _TEXT_DERIVATION.format(name="weights")
        )
        (project / "elbi.dev.yaml").write_text(
            "data:\n  model: ./model.txt\n  weights: ./weights.txt\n"
        )
        app.state.reload_project()

        detail = http.get("/api/derivations/weights_text")
        assert detail.status_code == 200, detail.text
        assert detail.json()["rendered"] == "w1"
