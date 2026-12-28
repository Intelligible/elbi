"""The app never passes off an output saved earlier as today's.

An agent saves an analysis over the app's own MCP endpoint, the data behind it are
corrected and synced again, and the derivation page is read back over the API.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("deltalake")
pytest.importorskip("duckdb")

_SOURCE = """\
from elbi_core import Artifact


def total(ctx):
    amounts = [int(row["amount"]) for row in ctx.input("sales").rows]
    return Artifact.markdown(f"total={sum(amounts)}")
"""


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("STORAGE_URI", f"file://{tmp_path / 'warehouse'}")
    root = tmp_path / "proj"
    root.mkdir()
    (root / "sales.csv").write_text("id,amount\na,1\nb,2\n", encoding="utf-8")
    (root / "elbi.yaml").write_text(
        "project: t\nsources:\n  - name: sales\n    type: csv\n    path: ./sales.csv\n",
        encoding="utf-8",
    )
    return root


def _build(project: Path) -> Any:
    from elbi.serve import build

    return build(project)


def _save_as_an_agent(http: TestClient) -> None:
    reply = http.post(
        "/mcp/",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "propose_derivation",
                "arguments": {
                    "name": "total",
                    "source": _SOURCE,
                    "format": "markdown",
                    "inputs": ["sales"],
                },
            },
        },
        headers={"Accept": "application/json, text/event-stream"},
    )
    assert reply.status_code == 200, reply.text
    detail = http.get("/api/derivations/total")
    assert detail.status_code == 200, reply.text
    assert detail.json()["origin"] == "agent"
    assert detail.json()["rendered"] == "total=3"


def _correct_the_data(http: TestClient, project: Path) -> None:
    (project / "sales.csv").write_text("id,amount\na,1\nb,9\n", encoding="utf-8")
    sources = http.get("/api/warehouse/sources").json()
    source_id = next(s["id"] for s in sources if s["name"] == "sales")
    synced = http.post(f"/api/warehouse/sources/{source_id}/sync")
    assert synced.status_code == 200, synced.text


def _current(http: TestClient) -> dict[str, Any]:
    reply = http.get("/api/derivations/total/current")
    assert reply.status_code == 200, reply.text
    return dict(reply.json())


def _page(http: TestClient) -> str:
    return http.get("/api/exports/derivations/total/html").text


def test_a_corrected_value_shows_the_new_output_beside_the_saved_one(
    project: Path,
) -> None:
    with TestClient(_build(project)) as http:
        _save_as_an_agent(http)
        assert _current(http) == {"status": "current", "rendered": None}
        assert "Current output" not in _page(http)

        _correct_the_data(http, project)

        assert _current(http) == {"status": "changed", "rendered": "total=10"}
        page = _page(http)
        assert page.index("total=10") < page.index("total=3")
        assert "The result has changed since this was saved on" in page
        assert "Saved output" in page
        # What was saved stays on record.
        assert http.get("/api/derivations/total").json()["rendered"] == "total=3"


def test_an_output_that_cannot_be_checked_is_not_called_current(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from elbi_core import Runner
    from elbi_core.errors import DataBindingError

    def unavailable(*_args: object, **_kwargs: object) -> str:
        raise DataBindingError("the data are unavailable")

    with TestClient(_build(project)) as http:
        _save_as_an_agent(http)
        monkeypatch.setattr(Runner, "serve", unavailable)
        assert _current(http) == {"status": "unknown", "rendered": None}
        assert "could not check whether it is still current" in _page(http)


def test_an_analysis_that_crashes_is_not_a_server_error(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from elbi_core import Runner

    def crash(*_args: object, **_kwargs: object) -> str:
        raise ZeroDivisionError("division by zero")

    with TestClient(_build(project)) as http:
        _save_as_an_agent(http)
        monkeypatch.setattr(Runner, "serve", crash)
        assert _current(http) == {"status": "unknown", "rendered": None}
        assert "could not check whether it is still current" in _page(http)


def test_a_withheld_output_is_not_recomputed_and_shown(project: Path) -> None:
    app = _build(project)
    with TestClient(app) as http:
        _save_as_an_agent(http)
        _correct_the_data(http, project)
        app.state.withhold_rendering = lambda name: True
        assert _current(http) == {"status": "unknown", "rendered": None}
        assert http.get("/api/derivations/total").json()["rendered"] is None
        page = _page(http)
        assert "total=3" not in page
        assert "total=10" not in page


def test_an_unknown_derivation_has_no_current_output(project: Path) -> None:
    with TestClient(_build(project)) as http:
        assert http.get("/api/derivations/nope/current").status_code == 404
