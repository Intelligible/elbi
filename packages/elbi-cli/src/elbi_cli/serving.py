"""Serving that never returns an answer older than its inputs.

An out-of-date derivation is recomputed before the call returns, and a recompute that
fails raises instead of serving the earlier value.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, TypeVar
from weakref import WeakValueDictionary

from elbi_core import (
    Artifact,
    AuditEvent,
    AuditSink,
    ComponentError,
    DerivationError,
    NullAuditSink,
    Registry,
    Runner,
    Serve,
    stamp_provenance,
    validate_components,
)
from elbi_core.authoring import OutputCheck, check_output
from elbi_core.runner import PreviousAnswer, VersionedResult
from elbi_core.versioning import hash_json, inputs_version

ParamValues = Mapping[str, Any]

# The per-call cache key. Params are folded to canonical JSON rather than a tuple
# of items, so object/array param values (dicts/lists) stay hashable as keys.
_Key = tuple[str, str]
_T = TypeVar("_T")

# How much of the previous answer rides along with the current one, and for how long
# after the change.
_PREVIOUS_ROWS = 20
_PREVIOUS_CHARS = 2000
_PREVIOUS_MAX_AGE = 7 * 24 * 3600.0


def _params_key(params: ParamValues) -> str:
    return json.dumps(dict(params), sort_keys=True, default=str)


@dataclass(frozen=True)
class Served:
    """The last artifact computed for a key, with its version and time.

    The artifact rather than a rendering, so a format change re-renders from what was
    computed instead of recomputing it.
    """

    artifact: Artifact
    data_version: str
    computed_at: float
    # `computed_at` is this layer's TTL clock; `cached_at` is when the runner's cache
    # first computed the version (None without an entry).
    inputs_version: str
    cached_at: float | None
    # Whether this was read back from an earlier run's stored result.
    reused: bool = False
    previous: PreviousAnswer | None = None
    moving: tuple[str, ...] = ()

    @cached_property
    def output_hash(self) -> str:
        """Hash of the output, comparable to a verification record's ``data_hash``."""
        return hash_json(self.artifact.value)


@dataclass(frozen=True)
class ServeOutcome:
    """The result of a serve, with cache status for observability.

    ``text`` is the full render (what a resource read returns); ``preview`` is the
    context-sized inline text for the tool response; ``structured`` is the MCP
    ``structuredContent`` payload -- rows + count for a table, the full component
    objects + count for ``components`` -- else ``None``. ``version`` is the data
    version the served artifact was computed under, ``None`` when caching is off.
    ``freshness`` says whether a stored result was reused, and gives the previous
    answer when the inputs have changed since it.
    """

    text: str
    status: str  # "hit" | "miss" | "uncached"
    preview: str = ""
    structured: dict[str, Any] | None = None
    version: str | None = None
    served: Served | None = None  # the entry this was rendered from
    freshness: dict[str, Any] | None = None


class Serving:
    """A cache around a :class:`~elbi.Runner` that only returns current answers."""

    def __init__(
        self,
        registry: Registry,
        make_runner: Callable[[], Runner],
        *,
        clock: Callable[[], float] | None = None,
        audit: AuditSink | None = None,
    ) -> None:
        self._registry = registry
        self._make_runner = make_runner
        self._clock = clock if clock is not None else time.time
        self._last: dict[_Key, Served] = {}
        # Held weakly, so a turn lives only while a call holds or awaits it.
        self._locks: WeakValueDictionary[_Key, _Turn] = WeakValueDictionary()
        # The loop keeps only weak references to tasks.
        self._tasks: set[asyncio.Task[tuple[str, Served]]] = set()
        self._audit = audit if audit is not None else NullAuditSink()

    async def serve(self, name: str, params: ParamValues | None = None) -> ServeOutcome:
        """Serve ``name`` from cache or by computing it, and record one audit event.

        Every invocation produces exactly one event: an ``error`` when the run raises,
        otherwise an ``ok`` carrying the content-addressed version that produced the
        answer.
        """
        params = dict(params or {})
        try:
            outcome, version = await self._serve(name, params)
        except Exception as exc:
            self._record(name, params, "error", None, type(exc).__name__)
            raise
        self._record(name, params, "ok", version, None)
        return replace(outcome, version=version)

    async def _serve(
        self, name: str, params: ParamValues
    ) -> tuple[ServeOutcome, str | None]:
        """Answer from memory if current, else recompute; returns outcome and version.

        The serve contract is resolved first, so an internal derivation is refused
        before a runner is built or the data version computed -- that answer does not
        depend on the result, so computing one would burn the work and take an effect
        derivation's side effect for a call that is refused anyway.
        """
        contract = self._contract(name)
        key: _Key = (name, _params_key(params))
        cache = self._registry.get(name).cache

        if not cache.enabled:
            runner = self._make_runner()
            result = await self._compute(runner, name, params)
            served = Served(
                result.artifact,
                result.data_version,
                self._clock(),
                inputs_version(result.input_versions),
                None,
                moving=result.moving,
            )
            outcome = self._present(name, contract, "uncached", served)
            return outcome, None

        runner = self._make_runner()
        # Shielded, so a client that gives up on a slow derivation does not abandon the
        # run: it finishes, and a retry waits for it instead of starting a second one.
        task = asyncio.create_task(self._recompute(key, runner, name, params))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        status, served = await asyncio.shield(task)
        return self._present(name, contract, status, served), served.data_version

    async def _recompute(
        self, key: _Key, runner: Runner, name: str, params: ParamValues
    ) -> tuple[str, Served]:
        """Answer from memory if current, else compute and remember, one call per key.

        The version is read under the lock, because reading it runs any upstream
        derivation that is out of date.
        """
        max_age = self._registry.get(name).cache.max_age
        lock = self._locks.setdefault(key, _Turn())
        async with lock:
            data_version, _inputs = await _versions(runner, name, params)
            current = self._current(key, data_version, max_age)
            if current is not None:
                return "hit", current
            stored_at = await _in_thread(lambda: runner.computed_at(data_version))
            result = await self._compute(runner, name, params)
            served = await self._served(runner, result)
            # An answer that was not stored is not the one `previous_answer` describes.
            if served.cached_at is not None:
                previous = await _in_thread(
                    lambda: runner.previous_answer(name, params)
                )
                served = replace(
                    served, reused=stored_at == served.cached_at, previous=previous
                )
            self._last[key] = served
        return "miss", served

    def _current(self, key: _Key, version: str, max_age: float | None) -> Served | None:
        last = self._last.get(key)
        if last is None or last.data_version != version:
            return None
        if max_age is not None and self._clock() - last.computed_at >= max_age:
            return None
        return last

    async def _compute(
        self, runner: Runner, name: str, params: ParamValues
    ) -> VersionedResult:
        """Run the derivation off the event loop; the result names its own versions.

        A ``components`` artifact is validated here, once per computation, so a
        malformed item is refused on the miss that would have cached it and never
        reaches a hit or the search corpus.
        """
        result = await _in_thread(lambda: runner.run_versioned(name, dict(params)))
        if self._contract(name).format == "components":
            try:
                validate_components(result.artifact.value)
            except ComponentError as exc:
                raise ComponentError(f"derivation {name!r}: {exc}") from None
        return result

    async def _served(self, runner: Runner, result: VersionedResult) -> Served:
        cached_at = await _in_thread(lambda: runner.computed_at(result.data_version))
        # An artifact read back from the runner's cache is as old as that entry, so a
        # restart does not extend its maximum age.
        now = self._clock()
        computed_at = now if cached_at is None else min(now, cached_at)
        return Served(
            result.artifact,
            result.data_version,
            computed_at,
            inputs_version(result.input_versions),
            cached_at,
            moving=result.moving,
        )

    async def check(self, name: str, served: Served) -> OutputCheck | None:
        """Run the derivation's saved checks on ``served``, or None if it has none."""
        derivation = self._registry.get(name)
        return await _in_thread(
            lambda: check_output(self._make_runner(), derivation, served.artifact)
        )

    def _present(
        self, name: str, contract: Serve, status: str, served: Served
    ) -> ServeOutcome:
        """Render an artifact for serving.

        For a ``components`` contract with a known ``data_version``, every item is
        stamped with this derivation's name and *this artifact's* version (the
        value was validated as a list of components when it was computed), plus the
        data it rests on and when that version was first computed. Both come from
        stored state, so serving an unchanged version twice stamps the same thing.
        """
        artifact = served.artifact
        if contract.format == "components":
            artifact = Artifact.components(
                [
                    stamp_provenance(
                        item,
                        derivation=name,
                        derivation_version=served.data_version,
                        inputs_version=served.inputs_version,
                        computed_at=_iso_utc(served.cached_at),
                    )
                    for item in artifact.value
                ]
            )
        return ServeOutcome(
            text=contract.render(artifact),
            status=status,
            preview=contract.preview(artifact),
            structured=contract.structured(artifact),
            served=served,
            freshness=_freshness(
                contract, served, self._clock(), reused=status == "hit"
            ),
        )

    def _contract(self, name: str) -> Serve:
        """The derivation's serve contract; an internal derivation has none to serve."""
        contract = self._registry.get(name).serve
        if contract is None:
            raise DerivationError(
                f"derivation {name!r} is internal (no serve contract) and "
                "cannot be served"
            )
        return contract

    def _record(
        self,
        name: str,
        params: ParamValues,
        outcome: str,
        version: str | None,
        error: str | None,
    ) -> None:
        self._audit.record(
            AuditEvent(
                derivation=name,
                timestamp=self._clock(),
                outcome=outcome,
                version=version,
                params=dict(params),
                error=error,
            )
        )


async def _versions(runner: Runner, name: str, params: ParamValues) -> tuple[str, str]:
    """The composite data version and the hash of its input versions alone."""
    version, _code, inputs = await _in_thread(
        lambda: runner.version_parts(name, params)
    )
    return version, inputs_version(inputs)


def _freshness(
    contract: Serve, served: Served, now: float, *, reused: bool
) -> dict[str, Any] | None:
    """What a reader needs to trust or question this answer, or None on a first one."""
    said: list[str] = []
    details: dict[str, Any] = {}
    if (reused or served.reused) and served.cached_at is not None:
        said.append(
            f"Saved result from {_iso_utc(served.cached_at)}. "
            "Its inputs and code have not changed since."
        )
    elif served.moving:
        said.append(
            f"{', '.join(served.moving)} kept changing while it was read. This answer "
            "describes one moment, and asking again may give a different one."
        )
    previous = served.previous
    if previous is not None and now - served.computed_at < _PREVIOUS_MAX_AGE:
        changed = ", ".join(previous.inputs_changed)
        when = _iso_utc(previous.computed_at)
        before = (
            contract.render(previous.artifact),
            contract.structured(previous.artifact),
        )
        after = contract.render(served.artifact), contract.structured(served.artifact)
        if before == after:
            said.append(f"The answer is the same as before {changed} changed ({when}).")
        else:
            said.append(
                f"The answer is different from the previous one ({when}), because "
                f"{changed} changed. If the difference matters to the question, tell "
                "the user what changed."
            )
            details = _excerpt(*before, contract.max_cells)
    return {"message": " ".join(said), **details} if said else None


def _excerpt(
    text: str, structured: dict[str, Any] | None, max_cells: int
) -> dict[str, Any]:
    """The previous answer, cut to a size that does not crowd out the current one."""
    if structured is not None and "rows" in structured:
        rows, total = structured["rows"], structured["row_count"]
        width = len(rows[0]) if rows and rows[0] else 1
        keep = min(_PREVIOUS_ROWS, max(1, max_cells // width))
        shown: dict[str, Any] = {"previous_answer": rows[:keep]}
        if total > keep:
            shown["previous_answer_note"] = f"First {keep} of {total} rows."
        return shown
    if len(text) > _PREVIOUS_CHARS:
        return {
            "previous_answer": text[:_PREVIOUS_CHARS],
            "previous_answer_note": f"First {_PREVIOUS_CHARS} characters.",
        }
    return {"previous_answer": text}


def _iso_utc(timestamp: float | None) -> str | None:
    if timestamp is None:
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(round(timestamp, 6)))


async def _in_thread(thunk: Callable[[], _T]) -> _T:
    """Run a blocking no-arg callable in a thread so the loop is never blocked."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, thunk)


class _Turn:
    """A lock that raises its holder's failure in the calls that waited behind it."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._failure: Exception | None = None

    async def __aenter__(self) -> None:
        before = self._failure
        await self._lock.acquire()
        failure = self._failure
        if failure is not None and failure is not before:
            self._lock.release()
            raise failure

    async def __aexit__(self, *exc_info: object) -> None:
        if isinstance(exc_info[1], Exception):
            self._failure = exc_info[1]
        self._lock.release()
