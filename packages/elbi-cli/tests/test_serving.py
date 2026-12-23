"""Tests for always-current serving."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

import pytest

from elbi_cli.serving import ServeOutcome, Serving
from elbi_core import (
    Artifact,
    AuditEvent,
    AuditSink,
    Context,
    Dataset,
    Registry,
    Runner,
    cache,
    derivation,
    param,
    serve,
)
from elbi_core.cache import LocalCacheStore
from elbi_core.config import DataBindings
from elbi_core.errors import ComponentError, DerivationError
from elbi_core.runner import VersionedResult


class _RecordingSink:
    """An audit sink that keeps events in memory for assertions."""

    def __init__(self) -> None:
        self.events: list[AuditEvent] = []

    def record(self, event: AuditEvent) -> None:
        self.events.append(event)


def _build(
    tmp_path: Path,
    *,
    never: bool = False,
    fail: list[bool] | None = None,
    audit: AuditSink | None = None,
):
    path = tmp_path / "n.txt"
    path.write_text("2", encoding="utf-8")
    registry = Registry()
    calls: list[int] = []
    fail = fail if fail is not None else [False]

    @derivation(
        inputs={"n": Dataset("n")},
        serve=serve.json(),
        cache=cache.never() if never else cache.auto(),
        registry=registry,
        name="value",
    )
    def value(ctx: Context) -> Artifact:
        calls.append(1)
        if fail[0]:
            raise RuntimeError("boom")
        return Artifact.json(int(ctx.input("n").rows[0]["value"]))

    # The fixture file is a single-column CSV-ish; load via a real CSV.
    (tmp_path / "n.csv").write_text("value\n2\n", encoding="utf-8")
    bindings = DataBindings(bindings={"n": "n.csv"})

    def make_runner() -> Runner:
        return Runner(registry, bindings=bindings, base_dir=tmp_path)

    serving = Serving(registry, make_runner, audit=audit)
    return serving, tmp_path, calls, fail


def test_miss_then_hit(tmp_path: Path) -> None:
    serving, _base, calls, _ = _build(tmp_path)

    async def scenario() -> None:
        first = await serving.serve("value")
        assert first.status == "miss" and first.text == "2"
        second = await serving.serve("value")
        assert second.status == "hit" and second.text == "2"
        assert len(calls) == 1

    asyncio.run(scenario())


def test_a_changed_input_is_recomputed_before_the_call_returns(tmp_path: Path) -> None:
    serving, base, calls, _ = _build(tmp_path)

    async def scenario() -> None:
        first = await serving.serve("value")
        (base / "n.csv").write_text("value\n9\n", encoding="utf-8")
        changed = await serving.serve("value")
        assert changed.status == "miss" and changed.text == "9"
        assert changed.version != first.version
        assert (await serving.serve("value")).status == "hit"
        assert len(calls) == 2

    asyncio.run(scenario())


def test_uncached_recomputes_every_call(tmp_path: Path) -> None:
    serving, _base, calls, _ = _build(tmp_path, never=True)

    async def scenario() -> None:
        a = await serving.serve("value")
        b = await serving.serve("value")
        assert a.status == "uncached" and b.status == "uncached"
        assert len(calls) == 2

    asyncio.run(scenario())


def test_a_failed_recompute_raises_instead_of_serving_the_old_value(
    tmp_path: Path,
) -> None:
    fail = [False]
    serving, base, _calls, _ = _build(tmp_path, fail=fail)

    async def scenario() -> None:
        await serving.serve("value")
        (base / "n.csv").write_text("value\n9\n", encoding="utf-8")
        fail[0] = True
        for _ in range(2):  # every call, not only the one that found the change
            with pytest.raises(RuntimeError, match="boom"):
                await serving.serve("value")
        fail[0] = False
        assert (await serving.serve("value")).text == "9"

    asyncio.run(scenario())


def test_ttl_freshness(tmp_path: Path) -> None:
    (tmp_path / "n.csv").write_text("value\n2\n", encoding="utf-8")
    registry = Registry()

    @derivation(
        inputs={"n": Dataset("n")},
        serve=serve.json(),
        cache=cache.auto(ttl=10),
        registry=registry,
        name="value",
    )
    def value(ctx: Context) -> Artifact:
        return Artifact.json(int(ctx.input("n").rows[0]["value"]))

    bindings = DataBindings(bindings={"n": "n.csv"})
    now = [0.0]
    serving = Serving(
        registry,
        lambda: Runner(registry, bindings=bindings, base_dir=tmp_path),
        clock=lambda: now[0],
    )

    async def scenario() -> None:
        assert (await serving.serve("value")).status == "miss"
        now[0] = 5.0
        assert (await serving.serve("value")).status == "hit"  # within ttl
        now[0] = 20.0
        assert (await serving.serve("value")).status == "miss"  # ttl passed
        assert (await serving.serve("value")).status == "hit"  # and restarted

    asyncio.run(scenario())


def test_expire_does_not_extend_a_ttl(tmp_path: Path) -> None:
    (tmp_path / "n.csv").write_text("value\n2\n", encoding="utf-8")
    registry = Registry()
    calls: list[int] = []
    with pytest.warns(FutureWarning):
        policy = cache.auto(ttl=10, expire=100)

    @derivation(
        inputs={"n": Dataset("n")},
        serve=serve.json(),
        cache=policy,
        registry=registry,
        name="value",
    )
    def value(ctx: Context) -> Artifact:
        calls.append(1)
        return Artifact.json(int(ctx.input("n").rows[0]["value"]))

    bindings = DataBindings(bindings={"n": "n.csv"})
    now = [0.0]
    serving = Serving(
        registry,
        lambda: Runner(registry, bindings=bindings, base_dir=tmp_path),
        clock=lambda: now[0],
    )

    async def scenario() -> None:
        assert (await serving.serve("value")).status == "miss"  # cold
        now[0] = 50.0  # past ttl, short of expire
        assert (await serving.serve("value")).status == "miss"
        assert len(calls) == 2

    asyncio.run(scenario())


def test_expire_alone_is_a_hard_ceiling(tmp_path: Path) -> None:
    registry = Registry()
    calls: list[int] = []

    @derivation(
        serve=serve.json(), cache=cache.auto(expire=100), registry=registry, name="v"
    )
    def value(ctx: Context) -> Artifact:
        calls.append(1)
        return Artifact.json(len(calls))

    now = [0.0]
    store = LocalCacheStore(tmp_path / "cache")
    serving = Serving(
        registry,
        lambda: Runner(registry, store=store, clock=lambda: now[0]),
        clock=lambda: now[0],
    )

    async def scenario() -> None:
        await serving.serve("v")
        now[0] = 99.0
        assert (await serving.serve("v")).text == "1"
        now[0] = 100.0  # the inputs have not changed, only the age
        assert (await serving.serve("v")).text == "2"

    asyncio.run(scenario())


def test_a_failed_recompute_never_falls_back_to_a_persisted_value(
    tmp_path: Path,
) -> None:
    """The old value is in memory and on disk, and neither may answer for new data."""
    data = tmp_path / "n.csv"
    data.write_text("value\n2\n", encoding="utf-8")
    registry = Registry()

    @derivation(inputs={"n": Dataset("n")}, registry=registry)
    def upstream(ctx: Context) -> Artifact:
        n = int(ctx.input("n").rows[0]["value"])
        if n < 0:
            raise RuntimeError("negative")
        return Artifact.json(n)

    @derivation(inputs={"up": upstream}, serve=serve.json(), registry=registry)
    def total(ctx: Context) -> Artifact:
        return Artifact.json(ctx.input("up").value)

    def server() -> Serving:
        return Serving(
            registry,
            lambda: Runner(
                registry,
                bindings=DataBindings(bindings={"n": "n.csv"}),
                base_dir=tmp_path,
                store=LocalCacheStore(tmp_path / "cache"),
            ),
        )

    running = server()
    assert asyncio.run(running.serve("total")).text == "2"

    def break_upstream() -> None:
        data.write_text("value\n-1\n", encoding="utf-8")

    def delete_the_data() -> None:
        data.unlink()

    for breakage in (break_upstream, delete_the_data):
        breakage()
        for serving in (running, server()):  # before and after a restart
            with pytest.raises((RuntimeError, OSError)):
                asyncio.run(serving.serve("total"))

    data.write_text("value\n7\n", encoding="utf-8")
    assert asyncio.run(running.serve("total")).text == "7"


def test_a_retry_after_a_timeout_joins_the_run_in_progress() -> None:
    registry = Registry()
    started, release = threading.Event(), threading.Event()
    calls: list[int] = []

    @derivation(serve=serve.json(), registry=registry, name="slow")
    def slow(ctx: Context) -> Artifact:
        calls.append(1)
        started.set()
        release.wait(10)
        return Artifact.json(5)

    serving = Serving(registry, lambda: Runner(registry))

    async def scenario() -> None:
        first = asyncio.create_task(serving.serve("slow"))
        await asyncio.to_thread(started.wait, 10)
        first.cancel()  # what a client's timeout does to the call
        with pytest.raises(asyncio.CancelledError):
            await first
        retry = asyncio.create_task(serving.serve("slow"))
        await asyncio.sleep(0.05)
        release.set()
        assert (await retry).text == "5"
        assert len(calls) == 1

    asyncio.run(scenario())


def test_a_restart_does_not_extend_a_ttl(tmp_path: Path) -> None:
    (tmp_path / "n.csv").write_text("value\n2\n", encoding="utf-8")
    registry = Registry()
    calls: list[int] = []

    @derivation(
        inputs={"n": Dataset("n")},
        serve=serve.json(),
        cache=cache.auto(ttl=10),
        registry=registry,
        name="value",
    )
    def value(ctx: Context) -> Artifact:
        calls.append(1)
        return Artifact.json(1)

    now = [1000.0]

    def restarted() -> Serving:
        return Serving(
            registry,
            lambda: Runner(
                registry,
                bindings=DataBindings(bindings={"n": "n.csv"}),
                base_dir=tmp_path,
                store=LocalCacheStore(tmp_path / "cache"),
                clock=lambda: now[0],
            ),
            clock=lambda: now[0],
        )

    asyncio.run(restarted().serve("value"))
    now[0] += 8
    second = restarted()
    asyncio.run(second.serve("value"))
    assert len(calls) == 1  # read back from disk, already 8 seconds old
    now[0] += 4
    asyncio.run(second.serve("value"))
    assert len(calls) == 2


def test_concurrent_calls_share_one_recompute(tmp_path: Path) -> None:
    serving, base, calls, _ = _build(tmp_path)

    async def scenario() -> None:
        await serving.serve("value")
        (base / "n.csv").write_text("value\n9\n", encoding="utf-8")
        outcomes = await asyncio.gather(*(serving.serve("value") for _ in range(8)))
        assert {outcome.text for outcome in outcomes} == {"9"}
        assert len(calls) == 2

    asyncio.run(scenario())
    # The lock is not tied to the loop that first used it.
    (base / "n.csv").write_text("value\n5\n", encoding="utf-8")
    asyncio.run(_expect_five(serving))
    assert len(calls) == 3


async def _expect_five(serving: Serving) -> None:
    outcomes = await asyncio.gather(*(serving.serve("value") for _ in range(8)))
    assert {outcome.text for outcome in outcomes} == {"5"}


def test_a_waiting_call_gets_the_failure_it_waited_on() -> None:
    registry = Registry()
    started, release = threading.Event(), threading.Event()
    calls: list[int] = []

    @derivation(serve=serve.json(), registry=registry, name="value")
    def value(ctx: Context) -> Artifact:
        calls.append(1)
        if len(calls) == 1:
            started.set()
            release.wait(10)
            raise RuntimeError("boom")
        return Artifact.json(2)

    serving = Serving(registry, lambda: Runner(registry))

    async def scenario() -> None:
        first = asyncio.create_task(serving.serve("value"))
        await asyncio.to_thread(started.wait, 10)
        second = asyncio.create_task(serving.serve("value"))
        await asyncio.sleep(0.05)
        assert len(calls) == 1  # the second call is waiting, not computing
        release.set()
        for waited in (first, second):
            with pytest.raises(RuntimeError, match="boom"):
                await waited
        assert len(calls) == 1
        assert (await serving.serve("value")).text == "2"

    asyncio.run(scenario())


def _report_over_a_slow_step(
    tmp_path: Path,
) -> tuple[Serving, list[int], threading.Event, threading.Event]:
    """A served ``report`` over an internal ``slow_step`` that waits to be released."""
    (tmp_path / "n.csv").write_text("value\n2\n", encoding="utf-8")
    registry = Registry()
    started, release = threading.Event(), threading.Event()
    slow_calls: list[int] = []

    @derivation(inputs={"n": Dataset("n")}, registry=registry, name="slow_step")
    def slow_step(ctx: Context) -> Artifact:
        slow_calls.append(1)
        started.set()
        release.wait(10)
        return Artifact.json(int(ctx.input("n").rows[0]["value"]))

    @derivation(
        inputs={"s": slow_step}, serve=serve.json(), registry=registry, name="report"
    )
    def report(ctx: Context) -> Artifact:
        return Artifact.json(ctx.input("s").value)

    store = LocalCacheStore(tmp_path / "cache")
    serving = Serving(
        registry,
        lambda: Runner(
            registry,
            bindings=DataBindings(bindings={"n": "n.csv"}),
            base_dir=tmp_path,
            store=store,
        ),
    )
    return serving, slow_calls, started, release


def test_concurrent_calls_share_one_run_of_an_upstream_step(tmp_path: Path) -> None:
    # docs/caching.md tells users to put a slow step in its own derivation, and says
    # calls that arrive during a recompute wait for it.
    serving, slow_calls, started, release = _report_over_a_slow_step(tmp_path)

    async def scenario() -> None:
        calls = [asyncio.create_task(serving.serve("report")) for _ in range(4)]
        await asyncio.to_thread(started.wait, 10)
        await asyncio.sleep(0.05)  # long enough for another call to start its own run
        release.set()
        outcomes = await asyncio.gather(*calls)
        assert {outcome.text for outcome in outcomes} == {"2"}
        assert len(slow_calls) == 1

    asyncio.run(scenario())


def test_a_retry_after_a_timeout_joins_an_upstream_run(tmp_path: Path) -> None:
    serving, slow_calls, started, release = _report_over_a_slow_step(tmp_path)

    async def scenario() -> None:
        first = asyncio.create_task(serving.serve("report"))
        await asyncio.to_thread(started.wait, 10)
        first.cancel()  # what a client's timeout does to the call
        with pytest.raises(asyncio.CancelledError):
            await first
        retry = asyncio.create_task(serving.serve("report"))
        await asyncio.sleep(0.05)
        release.set()
        assert (await retry).text == "2"
        assert len(slow_calls) == 1

    asyncio.run(scenario())


def test_a_run_longer_than_its_ttl_is_still_reused() -> None:
    registry = Registry()
    now = [0.0]
    calls: list[int] = []

    @derivation(
        serve=serve.json(), cache=cache.auto(ttl=10), registry=registry, name="v"
    )
    def value(ctx: Context) -> Artifact:
        calls.append(1)
        now[0] += 30  # the run takes three times its ttl
        return Artifact.json(len(calls))

    serving = Serving(
        registry, lambda: Runner(registry, clock=lambda: now[0]), clock=lambda: now[0]
    )

    async def scenario() -> None:
        assert (await serving.serve("v")).text == "1"
        assert (await serving.serve("v")).status == "hit"
        now[0] += 10  # the ttl, counted from when the run finished
        assert (await serving.serve("v")).text == "2"

    asyncio.run(scenario())


# --- Governance seams (Gap 5: audit trail + authorizer) ---


def test_uncached_serve_audits_without_a_version(tmp_path: Path) -> None:
    sink = _RecordingSink()
    serving, _base, _calls, _ = _build(tmp_path, never=True, audit=sink)

    async def scenario() -> None:
        await serving.serve("value")

    asyncio.run(scenario())
    assert sink.events[0].outcome == "ok"
    assert sink.events[0].version is None


def test_run_error_is_audited_then_reraised(tmp_path: Path) -> None:
    sink = _RecordingSink()
    serving, _base, _calls, _ = _build(tmp_path, never=True, fail=[True], audit=sink)

    async def scenario() -> None:
        with pytest.raises(RuntimeError, match="boom"):
            await serving.serve("value")

    asyncio.run(scenario())
    assert len(sink.events) == 1
    assert sink.events[0].outcome == "error"
    assert sink.events[0].error == "RuntimeError"


def test_serve_records_an_ok_event_with_version(tmp_path: Path) -> None:
    sink = _RecordingSink()
    serving, _base, _calls, _ = _build(tmp_path, audit=sink)

    async def scenario() -> None:
        await serving.serve("value")

    asyncio.run(scenario())
    assert len(sink.events) == 1
    event = sink.events[0]
    assert event.derivation == "value"
    assert event.outcome == "ok"
    assert event.version is not None  # the content-addressed provenance


def test_a_recompute_is_audited_under_the_new_version(tmp_path: Path) -> None:
    sink = _RecordingSink()
    serving, base, _calls, _ = _build(tmp_path, audit=sink)

    async def scenario() -> tuple[ServeOutcome, ServeOutcome]:
        first = await serving.serve("value")
        (base / "n.csv").write_text("value\n9\n", encoding="utf-8")
        return first, await serving.serve("value")

    first, changed = asyncio.run(scenario())
    assert first.version != changed.version
    assert [event.version for event in sink.events] == [first.version, changed.version]


def test_a_cached_serve_renders_the_same_as_an_uncached_one(tmp_path: Path) -> None:
    """A hit renders the cached artifact, so it has to agree with the long way round.

    Every field but the cache status: a hit that rendered differently would be a
    different answer to the same question depending on how recently it was asked.
    """
    serving, _base, _calls, _ = _build(tmp_path)

    async def scenario() -> tuple[ServeOutcome, ServeOutcome]:
        cold = await serving.serve("value")
        warm = await serving.serve("value")
        return cold, warm

    cold, warm = asyncio.run(scenario())

    # The paths first: if both calls missed, everything below proves nothing.
    assert (cold.status, warm.status) == ("miss", "hit")
    assert warm.text == cold.text
    assert warm.preview == cold.preview
    assert warm.structured == cold.structured


def test_structured_params_are_servable_and_keyed(tmp_path: Path) -> None:
    # Regression: object/array params must not break the per-call cache key, which
    # previously hashed param values directly (a dict/list value is unhashable).
    registry = Registry()

    @derivation(
        params={"record": param.object(), "ids": param.array(items="integer")},
        serve=serve.json(),
        registry=registry,
        name="echo",
    )
    def echo(ctx: Context) -> Artifact:
        return Artifact.json({"n": len(ctx.param("record")), "ids": ctx.param("ids")})

    serving = Serving(registry, lambda: Runner(registry, base_dir=tmp_path))

    async def scenario() -> None:
        args = {"record": {"a": 1, "b": 2}, "ids": [3, 1, 2]}
        assert (await serving.serve("echo", args)).status == "miss"
        assert (await serving.serve("echo", args)).status == "hit"  # same params
        other = await serving.serve("echo", {"record": {"a": 1}, "ids": [9]})
        assert other.status == "miss"  # different params → distinct cache key

    asyncio.run(scenario())


# --- Components provenance stamping ---


def _build_components(tmp_path: Path, *, never: bool = False):
    """A components-serving derivation whose one fact echoes the input value, so a
    changed input produces a visibly different component to test staleness against.
    """
    (tmp_path / "n.csv").write_text("value\n2\n", encoding="utf-8")
    registry = Registry()

    @derivation(
        inputs={"n": Dataset("n")},
        serve=serve.components(),
        cache=cache.never() if never else cache.auto(),
        registry=registry,
        name="facts",
    )
    def facts(ctx: Context) -> Artifact:
        value = ctx.input("n").rows[0]["value"]
        return Artifact.components(
            [
                {
                    "id": "test/n_value",
                    "type": "column",
                    "scope": {"source": "n"},
                    "statement": f"n is {value}.",
                }
            ]
        )

    bindings = DataBindings(bindings={"n": "n.csv"})
    serving = Serving(
        registry, lambda: Runner(registry, bindings=bindings, base_dir=tmp_path)
    )
    return serving, tmp_path


def _stamped(outcome: ServeOutcome) -> dict:
    return outcome.structured["components"][0]


def test_components_miss_stamps_derivation_and_version(tmp_path: Path) -> None:
    serving, _base = _build_components(tmp_path)

    async def scenario() -> ServeOutcome:
        return await serving.serve("facts")

    outcome = asyncio.run(scenario())
    assert outcome.status == "miss"
    component = _stamped(outcome)
    assert component["provenance"]["derivation"] == "facts"
    assert component["provenance"]["derivation_version"]
    assert "- n is 2." in outcome.text


def test_components_hit_keeps_the_same_stamped_version(tmp_path: Path) -> None:
    serving, _base = _build_components(tmp_path)

    async def scenario() -> tuple[ServeOutcome, ServeOutcome]:
        first = await serving.serve("facts")
        second = await serving.serve("facts")
        return first, second

    first, second = asyncio.run(scenario())
    assert second.status == "hit"
    assert _stamped(second)["provenance"] == _stamped(first)["provenance"]


def test_components_freshness_is_stable_for_a_version_and_moves_with_data(
    tmp_path: Path,
) -> None:
    from elbi_core.cache import LocalCacheStore

    serving, base = _build_components(tmp_path)
    now = [1_800_000_000.0]
    store = LocalCacheStore(tmp_path / "cache")
    registry = serving._registry

    def make_runner() -> Runner:
        return Runner(
            registry,
            bindings=DataBindings(bindings={"n": "n.csv"}),
            base_dir=base,
            store=store,
            clock=lambda: now[0],
        )

    serving._make_runner = make_runner

    async def serve_once() -> dict:
        return _stamped(await serving.serve("facts"))["provenance"]

    first = asyncio.run(serve_once())
    again = asyncio.run(serve_once())  # a hit
    assert again == first
    assert first["computed_at"] == "2027-01-15T08:00:00Z"

    # A restarted server (new Serving, same persisted cache) stamps the same values:
    # the time comes from the stored entry, not from when this process looked.
    restarted = Serving(registry, make_runner)
    assert _stamped(asyncio.run(restarted.serve("facts")))["provenance"] == first

    now[0] += 500  # the data changes later, so the new version is computed later
    (base / "n.csv").write_text("value\n9\n", encoding="utf-8")
    fresh = Serving(registry, make_runner)
    moved = _stamped(asyncio.run(fresh.serve("facts")))["provenance"]
    assert moved["inputs_version"] != first["inputs_version"]
    assert moved["derivation_version"] != first["derivation_version"]
    assert moved["computed_at"] != first["computed_at"]


def test_components_recompute_is_stamped_with_the_new_version(tmp_path: Path) -> None:
    serving, base = _build_components(tmp_path)

    async def scenario() -> tuple[ServeOutcome, ServeOutcome]:
        first = await serving.serve("facts")
        (base / "n.csv").write_text("value\n9\n", encoding="utf-8")
        return first, await serving.serve("facts")

    first, changed = asyncio.run(scenario())
    assert "- n is 9." in changed.text
    stamp = _stamped(changed)["provenance"]
    assert stamp["derivation_version"] == changed.version
    assert (
        stamp["derivation_version"]
        != (_stamped(first)["provenance"]["derivation_version"])
    )


def test_components_uncached_still_gets_a_version_stamped(tmp_path: Path) -> None:
    """Uncached normally skips computing a version at all; `components` is the one
    format that needs it anyway, to stamp provenance.
    """
    serving, _base = _build_components(tmp_path, never=True)

    async def scenario() -> ServeOutcome:
        return await serving.serve("facts")

    outcome = asyncio.run(scenario())
    assert outcome.status == "uncached"
    assert _stamped(outcome)["provenance"]["derivation_version"]
    assert _stamped(outcome)["provenance"]["inputs_version"]
    assert "computed_at" not in _stamped(outcome)["provenance"]


def test_components_uncached_stamps_the_version_it_was_computed_from(
    tmp_path: Path,
) -> None:
    """The version is read before computing, so an input that changes mid-run can
    only make the stamp look older than the data, never newer.
    """
    serving, base = _build_components(tmp_path, never=True)
    make_runner = serving._make_runner
    before = make_runner().data_version("facts", {})

    def runner_whose_input_changes_mid_run() -> Runner:
        runner = make_runner()
        compute = runner.run_versioned

        def run(name: str, params: Any = None) -> VersionedResult:
            result = compute(name, params)
            (base / "n.csv").write_text("value\n9\n", encoding="utf-8")
            return result

        runner.run_versioned = run  # type: ignore[method-assign]
        return runner

    serving._make_runner = runner_whose_input_changes_mid_run
    outcome = asyncio.run(serving.serve("facts"))
    assert "- n is 2." in outcome.text  # computed from the old input
    assert make_runner().data_version("facts", {}) != before  # the input did change
    assert _stamped(outcome)["provenance"]["derivation_version"] == before


def test_components_author_fields_are_kept_around_the_stamp(tmp_path: Path) -> None:
    (tmp_path / "n.csv").write_text("value\n2\n", encoding="utf-8")
    registry = Registry()

    @derivation(
        inputs={"n": Dataset("n")},
        serve=serve.components(),
        registry=registry,
        name="facts",
    )
    def facts(ctx: Context) -> Artifact:
        return Artifact.components(
            [
                {
                    "id": "test/rule",
                    "type": "domain_knowledge",
                    "scope": {"source": "n"},
                    "statement": "Analysts should double-check n above 100.",
                    "provenance": {"source": "human", "author": "analyst@example.com"},
                }
            ]
        )

    bindings = DataBindings(bindings={"n": "n.csv"})
    serving = Serving(
        registry, lambda: Runner(registry, bindings=bindings, base_dir=tmp_path)
    )

    async def scenario() -> ServeOutcome:
        return await serving.serve("facts")

    outcome = asyncio.run(scenario())
    provenance = _stamped(outcome)["provenance"]
    assert provenance["source"] == "human"
    assert provenance["author"] == "analyst@example.com"
    assert provenance["derivation"] == "facts"  # set by the serving derivation


def test_components_malformed_item_is_refused_when_served(tmp_path: Path) -> None:
    """Validation runs once per computation, on the miss, so a bad item is never
    cached, served stale or searched.
    """
    (tmp_path / "n.csv").write_text("value\n2\n", encoding="utf-8")
    registry = Registry()

    @derivation(
        inputs={"n": Dataset("n")},
        serve=serve.components(),
        registry=registry,
        name="facts",
    )
    def facts(ctx: Context) -> Artifact:
        return Artifact.components([{"id": "no-namespace", "statement": "n is 2."}])

    bindings = DataBindings(bindings={"n": "n.csv"})
    serving = Serving(
        registry, lambda: Runner(registry, bindings=bindings, base_dir=tmp_path)
    )
    with pytest.raises(ComponentError, match="derivation 'facts': item 0"):
        asyncio.run(serving.serve("facts"))


def test_serving_internal_derivation_is_rejected(tmp_path: Path) -> None:
    registry = Registry()

    @derivation(registry=registry, name="internal")
    def internal(ctx: Context) -> Artifact:  # no serve contract
        return Artifact.json(1)

    serving = Serving(registry, lambda: Runner(registry, base_dir=tmp_path))

    async def scenario() -> None:
        with pytest.raises(DerivationError, match="internal"):
            await serving.serve("internal")

    asyncio.run(scenario())
