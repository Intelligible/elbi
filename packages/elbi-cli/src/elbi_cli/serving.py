"""Always-current serving for derivations.

A served answer is never older than its inputs: an unchanged derivation is answered from
memory, and one whose data or code has changed, or which has reached its maximum age, is
recomputed before the call returns. A recompute that fails raises, since the earlier
value is known to be out of date. Concurrent calls for the same out-of-date answer share
one recompute; derivations with caching disabled are always computed fresh.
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
from elbi_core.versioning import hash_json, inputs_version

ParamValues = Mapping[str, Any]

# The per-call cache key. Params are folded to canonical JSON rather than a tuple
# of items, so object/array param values (dicts/lists) stay hashable as keys.
_Key = tuple[str, str]
_T = TypeVar("_T")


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
    """

    text: str
    status: str  # "hit" | "miss" | "uncached"
    preview: str = ""
    structured: dict[str, Any] | None = None
    version: str | None = None
    served: Served | None = None  # the entry this was rendered from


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
        # One recompute per key at a time. Held weakly, so a lock lives only while a
        # call holds or awaits it.
        self._locks: WeakValueDictionary[_Key, asyncio.Lock] = WeakValueDictionary()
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
            # Caching is off, so no version is computed for anything else here --
            # except a `components` contract, which needs one to stamp provenance.
            # Read before computing, as the cached path does, so the stamp never
            # names a newer version than the one the artifact was computed under.
            data_version, inputs = (
                await _versions(runner, name, params)
                if contract.format == "components"
                else ("", "")
            )
            artifact = await self._compute(runner, name, params)
            served = Served(artifact, data_version, self._clock(), inputs, None)
            outcome = self._present(name, contract, "uncached", served)
            return outcome, None

        runner = self._make_runner()
        data_version, _inputs = await _versions(runner, name, params)
        current = self._current(key, data_version, cache.max_age)
        if current is not None:
            return self._present(name, contract, "hit", current), data_version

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
        """Compute and remember a current answer, one call at a time per key.

        Another call may have recomputed while this one waited, and the data may have
        moved again, so the version is read afresh under the lock. Each caller computes
        with its own runner and context, so one's failure is never handed to another.
        """
        max_age = self._registry.get(name).cache.max_age
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            data_version, inputs = await _versions(runner, name, params)
            current = self._current(key, data_version, max_age)
            if current is not None:
                return "hit", current
            artifact = await self._compute(runner, name, params)
            served = await self._served(runner, artifact, data_version, inputs)
            self._last[key] = served
        return "miss", served

    def _current(self, key: _Key, version: str, max_age: float | None) -> Served | None:
        """The remembered answer for ``key`` if it is still current, else ``None``."""
        last = self._last.get(key)
        if last is None or last.data_version != version:
            return None
        if max_age is not None and self._clock() - last.computed_at >= max_age:
            return None
        return last

    async def _compute(
        self, runner: Runner, name: str, params: ParamValues
    ) -> Artifact:
        """Run the derivation off the event loop and return its artifact.

        A ``components`` artifact is validated here, once per computation, so a
        malformed item is refused on the miss that would have cached it and never
        reaches a hit or the search corpus.
        """
        artifact = await _in_thread(lambda: runner.run(name, dict(params)))
        if self._contract(name).format == "components":
            try:
                validate_components(artifact.value)
            except ComponentError as exc:
                raise ComponentError(f"derivation {name!r}: {exc}") from None
        return artifact

    async def _served(
        self, runner: Runner, artifact: Artifact, data_version: str, inputs: str
    ) -> Served:
        cached_at = await _in_thread(lambda: runner.computed_at(data_version))
        # An artifact read back from the runner's cache is as old as that entry, so a
        # restart does not extend its maximum age.
        now = self._clock()
        computed_at = now if cached_at is None else min(now, cached_at)
        return Served(artifact, data_version, computed_at, inputs, cached_at)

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


def _iso_utc(timestamp: float | None) -> str | None:
    if timestamp is None:
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(round(timestamp, 6)))


async def _in_thread(thunk: Callable[[], _T]) -> _T:
    """Run a blocking no-arg callable in a thread so the loop is never blocked."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, thunk)
