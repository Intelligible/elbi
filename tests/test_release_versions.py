"""The four packages and MCP Registry listing carry the same release version.

Each package carries its version twice: ``version =`` in its ``pyproject.toml``, which
is what the wheel is stamped with and what PyPI indexes, and ``__version__`` in its
``__init__.py``, which is what ``elbi --version``, the update check's User-Agent and
``/api/version`` report. The MCP Registry manifest records the version of the server
and the PyPI package it launches.

Each package also pins its siblings with a ``>=`` floor, and those move with the
release: the packages are tested only against each other at the same version.

Read as text rather than imported or parsed: CI still runs Python 3.10, which has no
``tomllib``, and importing ``elbi`` loads FastAPI to compare a string.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("elbi", "elbi-agent", "elbi-cli", "elbi-core")


def _versions() -> dict[str, str]:
    found: dict[str, str] = {}
    for name in PACKAGES:
        package = ROOT / "packages" / name
        metadata = (package / "pyproject.toml").read_text()
        init = (package / "src" / name.replace("-", "_") / "__init__.py").read_text()
        for label, text, pattern in (
            ("pyproject.toml", metadata, r'^version = "([^"]+)"$'),
            ("__init__.py", init, r'^__version__ = "([^"]+)"$'),
        ):
            match = re.search(pattern, text, re.MULTILINE)
            assert match, f"{name}/{label} has no static version"
            found[f"{name}/{label}"] = match.group(1)
    return found


def _sibling_floors() -> dict[tuple[str, str], str]:
    floor_by_dependency: dict[tuple[str, str], str] = {}
    for name in PACKAGES:
        metadata = (ROOT / "packages" / name / "pyproject.toml").read_text()
        for match in re.finditer(
            r'"(elbi(?:-[a-z]+)?)(?:\[[^\]]*\])?>=([^",;]+)"', metadata
        ):
            floor_by_dependency[(name, match.group(1))] = match.group(2)
    return floor_by_dependency


def test_every_version_string_agrees() -> None:
    versions = _versions()
    manifest = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    versions["server.json/server"] = manifest["version"]
    for package in manifest["packages"]:
        versions[f"server.json/{package['identifier']}"] = package["version"]
    assert len(set(versions.values())) == 1, versions


def test_every_sibling_floor_is_the_release_version() -> None:
    # A stale floor resolves cleanly once the older sibling is on PyPI, so a user who
    # upgrades one package keeps a sibling that lacks the APIs it now calls.
    floors = _sibling_floors()
    assert set(floors) == {
        ("elbi", "elbi-agent"),
        ("elbi", "elbi-cli"),
        ("elbi", "elbi-core"),
        ("elbi-agent", "elbi-core"),
        ("elbi-cli", "elbi-core"),
        ("elbi-core", "elbi-cli"),
    }
    release_version = _versions()["elbi-core/pyproject.toml"]
    assert all(floor == release_version for floor in floors.values()), floors
