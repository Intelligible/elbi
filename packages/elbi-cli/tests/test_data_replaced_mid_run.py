"""A result is stored under the data it was read from, even if they were moving."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path

import pytest

from elbi_cli.serving import Serving
from elbi_core import Context, Dataset, Registry, Runner, derivation, serve
from elbi_core.cache import LocalCacheStore
from elbi_core.config import DataBindings
from elbi_core.data import Table
from elbi_core.errors import DataBindingError


class _Moving(DataBindings):
    """Bindings whose data are replaced at a chosen moment."""

    before_read: Callable[[], None] | None = None

    def load_dataset(self, dataset: str, base_dir: Path) -> Table:
        if self.before_read is not None:
            self.before_read()
        return super().load_dataset(dataset, base_dir)


class _Project:
    def __init__(self, base: Path) -> None:
        self.base = base
        self.runs: list[int] = []
        self.registry = Registry()

        @derivation(
            inputs={"d": Dataset("d")}, serve=serve.table(), registry=self.registry
        )
        def total(ctx: Context) -> list[dict[str, int]]:
            self.runs.append(1)
            return [{"total": sum(int(r["a"]) for r in ctx.input("d").rows)}]

    def write(self, value: int) -> None:
        (self.base / "d.csv").write_text(f"a\n{value}\n", encoding="utf-8")

    def runner(self, before_read: Callable[[], None] | None = None) -> Runner:
        bindings = _Moving(bindings={"d": "d.csv"})
        object.__setattr__(bindings, "before_read", before_read)
        return Runner(
            self.registry,
            bindings=bindings,
            base_dir=self.base,
            store=LocalCacheStore(self.base / "cache"),
        )


@pytest.fixture
def project(tmp_path: Path) -> _Project:
    project = _Project(tmp_path)
    project.write(1)
    return project


def test_data_replaced_before_the_read_are_not_stored_as_the_old_data(
    project: _Project,
) -> None:
    assert project.runner(lambda: project.write(100)).run("total").value == [
        {"total": 100}
    ]
    project.write(1)
    assert project.runner().run("total").value == [{"total": 1}]
    project.write(100)
    assert project.runner().run("total").value == [{"total": 100}]
    assert len(project.runs) == 2


def test_data_that_never_hold_still_are_refused_and_nothing_is_stored(
    project: _Project,
) -> None:
    values = iter(range(2, 100))
    with pytest.raises(DataBindingError, match="'d' kept changing"):
        project.runner(lambda: project.write(next(values))).run("total")
    assert project.runs == []
    assert not (project.base / "cache" / "ac").exists()


def test_the_server_remembers_an_answer_under_the_data_it_used(
    project: _Project,
) -> None:
    """The version is asked for, the data move, and only then does the run start."""
    moves = [lambda: project.write(100)]

    class Late(Runner):
        def computed_at(self, data_version: str) -> float | None:
            if moves:
                moves.pop()()
            return super().computed_at(data_version)

    def make() -> Runner:
        return Late(
            project.registry,
            bindings=DataBindings(bindings={"d": "d.csv"}),
            base_dir=project.base,
            store=LocalCacheStore(project.base / "cache"),
        )

    async def go() -> tuple[object, object]:
        serving = Serving(project.registry, make)
        first = await serving.serve("total")
        project.write(1)
        return first.structured, (await serving.serve("total")).structured

    first, second = asyncio.run(go())
    assert first == {"rows": [{"total": 100}], "row_count": 1}
    assert second == {"rows": [{"total": 1}], "row_count": 1}
