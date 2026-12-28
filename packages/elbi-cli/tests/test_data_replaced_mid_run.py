"""A result is stored under the data it was read from, even if they were moving."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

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
    binding: Any = "d.csv"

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

        @derivation(inputs={"t": total}, serve=serve.table(), registry=self.registry)
        def doubled(ctx: Context) -> list[dict[str, int]]:
            return [{"doubled": 2 * ctx.input("t").value[0]["total"]}]

    def write(self, value: int) -> None:
        (self.base / "d.csv").write_text(f"a\n{value}\n", encoding="utf-8")

    def runner(self, before_read: Callable[[], None] | None = None) -> Runner:
        bindings = _Moving(bindings={"d": self.binding})
        object.__setattr__(bindings, "before_read", before_read)
        return Runner(
            self.registry,
            bindings=bindings,
            base_dir=self.base,
            store=LocalCacheStore(self.base / "cache"),
        )


class _SqlProject(_Project):
    """The same project over a SQL table with a freshness probe."""

    def __init__(self, base: Path) -> None:
        super().__init__(base)
        self.binding = {
            "connection": f"sqlite:///{base / 'd.db'}",
            "query": "select a from d",
            "freshness": "select max(a) as a from d",
        }

    def write(self, value: int) -> None:
        with closing(sqlite3.connect(self.base / "d.db")) as db, db:
            db.execute("create table if not exists d (a integer)")
            db.execute("delete from d")
            db.execute("insert into d values (?)", (value,))


@pytest.fixture
def project(tmp_path: Path) -> _Project:
    project = _Project(tmp_path)
    project.write(1)
    return project


@pytest.fixture
def sql_project(tmp_path: Path) -> _Project:
    pytest.importorskip("sqlalchemy")
    project = _SqlProject(tmp_path)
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


def test_a_moving_file_is_read_three_times_however_deep_it_sits(
    project: _Project,
) -> None:
    values = iter(range(2, 100))
    with pytest.raises(DataBindingError, match="'d' kept changing"):
        project.runner(lambda: project.write(next(values))).run("doubled")
    assert next(values) == 5


def test_a_table_that_never_holds_still_is_answered_and_nothing_is_stored(
    sql_project: _Project,
) -> None:
    values = iter(range(2, 100))
    result = sql_project.runner(lambda: sql_project.write(next(values))).run("total")
    assert result.value == [{"total": 4}]  # the third read
    assert sql_project.runs == [1]
    assert not (sql_project.base / "cache" / "ac").exists()
    assert not (sql_project.base / "cache" / "answers").exists()


@pytest.mark.parametrize("kind", ["project", "sql_project"])
def test_data_that_settle_by_the_third_read_are_stored(
    kind: str, request: pytest.FixtureRequest
) -> None:
    project: _Project = request.getfixturevalue(kind)
    moves = [3, 2]

    def move() -> None:
        if moves:
            project.write(moves.pop())

    assert project.runner(move).run("total").value == [{"total": 3}]
    assert project.runner().run("total").value == [{"total": 3}]
    assert project.runs == [1]


def test_the_server_says_a_table_was_moving_and_does_not_reuse_the_answer(
    sql_project: _Project,
) -> None:
    values = iter(range(2, 100))
    moving = [True]

    def move() -> None:
        if moving[0]:
            sql_project.write(next(values))

    async def go() -> tuple[Any, Any]:
        serving = Serving(sql_project.registry, lambda: sql_project.runner(move))
        first = await serving.serve("total")
        moving[0] = False
        sql_project.write(3)  # what the last attempt fingerprinted before it read 4
        return first, await serving.serve("total")

    first, second = asyncio.run(go())
    assert first.structured == {"rows": [{"total": 4}], "row_count": 1}
    assert "d kept changing" in first.freshness["message"]
    assert second.structured == {"rows": [{"total": 3}], "row_count": 1}
    assert second.freshness is None


def test_a_moving_table_is_named_through_the_derivation_that_reads_it(
    sql_project: _Project,
) -> None:
    values = iter(range(2, 100))
    serving = Serving(
        sql_project.registry,
        lambda: sql_project.runner(lambda: sql_project.write(next(values))),
    )
    outcome = asyncio.run(serving.serve("doubled"))
    assert outcome.freshness is not None
    assert "d kept changing" in outcome.freshness["message"]


def test_an_answer_that_was_not_stored_is_not_compared_with_earlier_ones(
    sql_project: _Project,
) -> None:
    """The record holds 1 then 10, and neither pair of them describes this answer."""
    values = iter(range(12, 100))
    moving = [False]

    def move() -> None:
        if moving[0]:
            sql_project.write(next(values))

    async def go() -> list[Any]:
        serving = Serving(sql_project.registry, lambda: sql_project.runner(move))
        before = [await serving.serve("total")]
        sql_project.write(10)
        before.append(await serving.serve("total"))
        moving[0] = True
        sql_project.write(11)
        return [*before, await serving.serve("total")]

    _first, second, third = asyncio.run(go())
    assert second.freshness["previous_answer"] == [{"total": 1}]
    assert list(third.freshness) == ["message"]
    assert "previous one" not in third.freshness["message"]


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
