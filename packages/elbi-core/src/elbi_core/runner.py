"""Local runner: resolve inputs, compute with incremental caching, and serve.

Each derivation has a data version, ``hash(code, params, input versions)``; a
cached result for that version (within any TTL) is reused instead of recomputing.
A derivation input contributes its output version, giving early cutoff: a parent
that recomputes to the same output does not invalidate its children. Results are
held in an in-process session store and an optional persistent
:class:`CacheStore`. Nondeterministic derivations are cached but never drive early
cutoff.
"""

from __future__ import annotations

import secrets
import time
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import versioning
from .artifact import Artifact, coerce_artifact
from .cache import (
    AnswerRecord,
    AnswerStore,
    AnswerVersion,
    CachedResult,
    CachePolicy,
    CacheStore,
    MemoryCacheStore,
    derivation_tag,
)
from .config import DataBindings
from .context import Context
from .data import FileInput, Table
from .derivation import Derivation
from .errors import (
    CacheError,
    CycleError,
    DataBindingError,
    DerivationError,
    ParamError,
)
from .executor import DEFAULT as DEFAULT_EXECUTOR
from .executor import Executor
from .param import Param
from .registry import Registry
from .semantic_model import SemanticModel

ParamValues = Mapping[str, Any]


#: How many times a run reads a dataset that is replaced as it is being read.
_READ_ATTEMPTS = 3


class _DatasetChangedError(DataBindingError):
    """A dataset's version moved between fingerprinting it and reading it."""


@dataclass(frozen=True)
class VersionedResult:
    """A result with the exact versions it was computed from."""

    artifact: Artifact
    data_version: str
    input_versions: dict[str, str]
    # Datasets that changed during every read of them.
    moving: tuple[str, ...] = ()


@dataclass(frozen=True)
class PreviousAnswer:
    """The answer the same code gave before its inputs changed, and which ones did."""

    artifact: Artifact
    computed_at: float
    inputs_changed: tuple[str, ...]


class Runner:
    """Executes derivations from a registry, with incremental caching."""

    def __init__(
        self,
        registry: Registry,
        *,
        bindings: DataBindings | None = None,
        base_dir: Path | None = None,
        store: CacheStore | None = None,
        executor: Executor | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._registry = registry
        self._bindings = bindings if bindings is not None else DataBindings()
        self._base_dir = base_dir if base_dir is not None else Path.cwd()
        self._store = store
        self._executor = executor if executor is not None else DEFAULT_EXECUTOR
        self._session = MemoryCacheStore()
        self._clock = clock if clock is not None else time.time

    def run(
        self, name: str, params: ParamValues | None = None, *, fresh: bool = False
    ) -> Artifact:
        """Compute (or reuse the cached) artifact for derivation ``name``.

        ``fresh`` forces a real execution of ``name`` itself, bypassing the cache both
        for the read and the write, so an identical second run does not simply return
        the first's cached value. Its inputs (datasets and upstream derivations) are
        still resolved through the cache; only this derivation's compute re-runs. Used
        to check that a derivation is reproducible before it is certified.
        """
        return self._resolve(name, params or {}, stack=(), fresh=fresh)[0]

    def run_versioned(
        self, name: str, params: ParamValues | None = None
    ) -> VersionedResult:
        """Like :meth:`run`, with the versions the result was computed from.

        Asking for the version separately can name different data, if they change
        between the two calls.
        """
        artifact, _output, plan = self._resolve(name, params or {}, stack=())
        return VersionedResult(
            artifact=artifact,
            data_version=plan.data_version,
            input_versions=dict(plan.input_versions),
            moving=tuple(sorted(plan.moving)),
        )

    def serve(self, name: str, params: ParamValues | None = None) -> str:
        """Compute ``name`` and render it per its serve contract."""
        derivation = self._registry.get(name)
        if derivation.serve is None:
            raise DerivationError(
                f"derivation {name!r} is internal (no serve contract) and "
                "cannot be served; use run() to consume it"
            )
        artifact = self.run(name, params)
        return derivation.serve.render(artifact)

    def dataset(self, name: str) -> Table:
        """Load a bound dataset by name, independent of any derivation.

        Used to resolve a data contract's referential-integrity targets: a foreign key
        may reference a raw dataset, whose rows are needed to check membership.
        """
        return self._bindings.load_dataset(name, self._base_dir)

    def data_version(self, name: str, params: ParamValues | None = None) -> str:
        """Return the current data version for ``name`` without recomputing it.

        Fingerprints inputs (cheap for files / SQL freshness probes) and composes
        the version. Used by the serving layer to decide cache freshness.
        """
        return self._plan(name, params or {}, stack=()).data_version

    def version_parts(
        self, name: str, params: ParamValues | None = None
    ) -> tuple[str, str, dict[str, str]]:
        """Return ``name``'s data version and the components it composes.

        The tuple is ``(data_version, code_version, input_versions)``: the composite
        content hash, the code's own version, and each input's version by key.
        Decomposing the version lets a caller attribute a change to code versus data
        rather than seeing only that the composite moved. Does not recompute the result.
        """
        plan = self._plan(name, params or {}, stack=())
        return plan.data_version, plan.code_version, dict(plan.input_versions)

    def computed_at(self, data_version: str) -> float | None:
        """When the cache first computed ``data_version`` (epoch seconds).

        None when nothing is cached under it.
        """
        cached = self._get(data_version)
        return None if cached is None else cached.computed_at

    def previous_answer(
        self, name: str, params: ParamValues | None = None
    ) -> PreviousAnswer | None:
        """The answer before the one :meth:`run` last gave, if the same code made it.

        None when this derivation or one it reads from was edited since, so an analysis
        changed to stop showing something never has it repeated.
        """
        if not isinstance(self._store, AnswerStore):
            return None
        derivation = self._registry.get(name)
        resolved = _resolve_params(derivation, params or {})
        record = self._store.get_answer(_answer_key(name, resolved))
        if record is None or record.previous is None:
            return None
        now, before = record.current, record.previous
        if now.code_version != before.code_version:
            return None
        try:
            cached = self._store.get(before.data_version)
        except CacheError:
            return None
        if cached is None:
            return None
        keys = now.input_versions.keys() | before.input_versions.keys()
        return PreviousAnswer(
            artifact=cached.artifact,
            computed_at=before.computed_at,
            inputs_changed=tuple(
                _input_name(derivation, key)
                for key in sorted(keys)
                if now.input_versions.get(key) != before.input_versions.get(key)
            ),
        )

    def _remember(self, name: str, plan: _Plan, computed_at: float) -> None:
        """Record this as the current answer, keeping the one it replaces."""
        if not isinstance(self._store, AnswerStore):
            return
        key = _answer_key(name, plan.params)
        record = self._store.get_answer(key)
        if record is not None and record.current.data_version == plan.data_version:
            return
        current = AnswerVersion(
            data_version=plan.data_version,
            code_version=_chain_code(self._registry, plan.derivation),
            input_versions=dict(plan.input_versions),
            computed_at=computed_at,
        )
        try:
            self._store.put_answer(
                key,
                AnswerRecord(
                    current=current,
                    previous=None if record is None else record.current,
                    tags=(*plan.policy.tags, derivation_tag(name)),
                ),
            )
        except OSError as exc:
            warnings.warn(
                f"could not record the answer to {name!r}: {exc}", stacklevel=2
            )

    def _resolve(
        self,
        name: str,
        params: ParamValues,
        stack: tuple[str, ...],
        *,
        fresh: bool = False,
    ) -> tuple[Artifact, str, _Plan]:
        """The artifact, the version it exposes to consumers, and the plan it ran on."""
        for _attempt in range(_READ_ATTEMPTS - 1):
            try:
                return self._resolve_once(name, params, stack, fresh=fresh)
            except _DatasetChangedError:
                continue
        return self._resolve_once(name, params, stack, fresh=fresh, last=True)

    def _resolve_once(
        self,
        name: str,
        params: ParamValues,
        stack: tuple[str, ...],
        *,
        fresh: bool,
        last: bool = False,
    ) -> tuple[Artifact, str, _Plan]:
        plan = self._plan(name, params, stack)
        now = self._clock()
        if plan.policy.enabled and not fresh:
            cached = self._get(plan.data_version)
            if cached is not None and _fresh(cached, now, plan.policy.max_age):
                self._remember(name, plan, cached.computed_at)
                return cached.artifact, cached.output_version, plan

        resolved_inputs, moved = plan.materialize_inputs(last)
        if moved:
            # No fingerprint describes what was read, so nothing may match this result.
            plan.data_version = versioning.compose(
                plan.data_version, secrets.token_hex(8)
            )
            plan.moving |= moved
        artifact = coerce_artifact(
            self._executor.run(plan.derivation, Context(resolved_inputs, plan.params))
        )
        for key, handle in plan.files.items():
            if _changed(handle):
                raise DataBindingError(
                    f"file input {key!r} ({handle.path}) changed during the run, so "
                    "its result was discarded; run it again"
                )
        output_version = _output_version(artifact, plan.policy, plan.data_version)
        if moved:
            return artifact, output_version, plan

        if plan.policy.enabled and not fresh:
            # Aged from the end of the run, so one longer than its limit can be reused.
            now = self._clock()
            self._put(
                plan.data_version,
                CachedResult(
                    artifact=artifact,
                    output_version=output_version,
                    computed_at=now,
                    ttl=plan.policy.max_age,
                    # Tag with the derivation name so `delete` can purge its cache.
                    tags=(*plan.policy.tags, derivation_tag(name)),
                ),
            )
            self._remember(name, plan, now)
        return artifact, output_version, plan

    def _plan(self, name: str, params: ParamValues, stack: tuple[str, ...]) -> _Plan:
        if name in stack:
            cycle = " -> ".join((*stack, name))
            raise CycleError(f"dependency cycle detected: {cycle}")
        derivation = self._registry.get(name)
        resolved_params = _resolve_params(derivation, params)

        input_versions: dict[str, str] = {}
        dataset_inputs: dict[str, tuple[str, Table | None]] = {}
        upstream_inputs: dict[str, Artifact] = {}
        semantic_inputs: dict[str, SemanticModel] = {}
        moving: set[str] = set()

        for key, dataset in derivation.dataset_inputs().items():
            version, preloaded = self._bindings.version(dataset.name, self._base_dir)
            input_versions[f"dataset:{key}"] = version
            dataset_inputs[key] = (dataset.name, preloaded)

        file_inputs: dict[str, FileInput] = {}
        for key, file in derivation.file_inputs().items():
            handle = self._bindings.file_input(file.name, self._base_dir)
            input_versions[f"file:{key}"] = handle.sha256
            file_inputs[key] = handle

        for key, upstream in derivation.derivation_inputs().items():
            artifact, output_version, source = self._resolve(
                upstream.name, {}, (*stack, name)
            )
            moving |= source.moving
            input_versions[f"derivation:{key}"] = output_version
            upstream_inputs[key] = artifact

        for key, model in derivation.semantic_model_inputs().items():
            # The document's content versions the derivation, so editing a definition
            # invalidates the results derived from it.
            input_versions[f"semantic_model:{key}"] = versioning.hash_text(
                model.document_json
            )
            semantic_inputs[key] = model

        policy = derivation.cache
        code = policy.code_version or _code_version(derivation)
        data_version = versioning.derivation_version(
            code=code,
            params=versioning.params_version(resolved_params),
            input_versions=input_versions,
        )

        def materialize_inputs(last: bool) -> tuple[dict[str, Any], set[str]]:
            resolved: dict[str, Any] = {}
            moved: set[str] = set()
            for key, (dataset_name, preloaded) in dataset_inputs.items():
                if preloaded is not None:
                    resolved[key] = preloaded
                    continue
                resolved[key] = self._bindings.load_dataset(
                    dataset_name, self._base_dir
                )
                # Read after the version, so check that they describe the same data.
                version, _ = self._bindings.version(dataset_name, self._base_dir)
                if version == input_versions[f"dataset:{key}"]:
                    continue
                if not last:
                    raise _DatasetChangedError(dataset_name)
                if not self._bindings.reads_are_consistent(dataset_name):
                    raise DataBindingError(
                        f"dataset {dataset_name!r} kept changing while it was being "
                        "read, so no result was saved; run it again"
                    )
                moved.add(dataset_name)
            resolved.update(file_inputs)
            resolved.update(upstream_inputs)
            resolved.update(semantic_inputs)
            return resolved, moved

        return _Plan(
            derivation=derivation,
            params=resolved_params,
            data_version=data_version,
            code_version=code,
            input_versions=input_versions,
            policy=policy,
            materialize_inputs=materialize_inputs,
            files=file_inputs,
            moving=moving,
        )

    def _get(self, data_version: str) -> CachedResult | None:
        cached = self._session.get(data_version)
        if cached is not None:
            return cached
        if self._store is not None:
            cached = self._store.get(data_version)
            if cached is not None:
                self._session.put(data_version, cached)
            return cached
        return None

    def _put(self, data_version: str, result: CachedResult) -> None:
        self._session.put(data_version, result)
        if self._store is not None:
            try:
                self._store.put(data_version, result)
            except CacheError as exc:
                warnings.warn(
                    f"could not persist cache for {result.output_version[:12]}: {exc}",
                    stacklevel=2,
                )


class _Plan:
    """A resolved derivation ready to check the cache or compute."""

    def __init__(
        self,
        *,
        derivation: Derivation,
        params: Mapping[str, Any],
        data_version: str,
        code_version: str,
        input_versions: Mapping[str, str],
        policy: CachePolicy,
        materialize_inputs: Callable[[bool], tuple[dict[str, Any], set[str]]],
        files: Mapping[str, FileInput],
        moving: set[str],
    ) -> None:
        self.derivation = derivation
        self.params = params
        self.data_version = data_version
        self.code_version = code_version
        self.input_versions = input_versions
        self.policy = policy
        self.materialize_inputs = materialize_inputs
        self.files = files
        self.moving = moving


def _input_name(derivation: Derivation, version_key: str) -> str:
    """The name an input is known by in the project, rather than inside the code."""
    key = version_key.partition(":")[2]
    source = derivation.inputs.get(key)
    return str(getattr(source, "name", key))


def _answer_key(name: str, params: Mapping[str, Any]) -> str:
    return versioning.compose("answer", name, versioning.params_version(params))


def _chain_code(registry: Registry, derivation: Derivation) -> str:
    """The code version of a derivation together with every derivation it reads from."""
    own = derivation.cache.code_version or _code_version(derivation)
    upstream = (
        _chain_code(registry, registry.get(source.name))
        for _key, source in sorted(derivation.derivation_inputs().items())
    )
    return versioning.compose(own, *upstream)


def _changed(handle: FileInput) -> bool:
    """Whether a file input's content differs from what the run was planned on."""
    try:
        return versioning.hash_path(handle.path) != handle.sha256
    except OSError:
        return True


def _code_version(derivation: Derivation) -> str:
    """The code version of a derivation, by where its logic lives.

    Agent-authored derivations carry their logic as ``source`` (their ``compute``
    refuses to run in-process), so they are fingerprinted from that source;
    human-authored ones are fingerprinted from the compute function object.
    """
    if derivation.source is not None:
        return versioning.source_version(derivation.source)
    return versioning.code_version(derivation.compute)


def _fresh(result: CachedResult, now: float, max_age: float | None) -> bool:
    """Whether a cached result is younger than ``max_age``, not its stored ``ttl``."""
    return max_age is None or now - result.computed_at < max_age


def _output_version(artifact: Artifact, policy: CachePolicy, data_version: str) -> str:
    """Return the version a derivation exposes to consumers, for early cutoff.

    Deterministic derivations expose a hash of their output, so an unchanged
    output stops invalidation propagating. Nondeterministic ones expose their data
    version, as do opaque artifacts, whose arbitrary objects have no stable content
    hash; either way consumers recompute only when inputs or code change.
    """
    if not policy.deterministic or artifact.kind == "opaque":
        return data_version
    return versioning.compose("output", versioning.hash_json(artifact.value))


def _resolve_params(derivation: Derivation, supplied: ParamValues) -> dict[str, Any]:
    """Validate supplied params against the declared params and apply defaults."""
    declared: Mapping[str, Param] = derivation.params
    unknown = set(supplied) - set(declared)
    if unknown:
        known = ", ".join(sorted(declared)) or "(none)"
        raise ParamError(
            f"{derivation.name}: unknown parameter(s) {sorted(unknown)}; "
            f"declared: {known}"
        )

    resolved: dict[str, Any] = {}
    for pname, spec in declared.items():
        if pname in supplied:
            try:
                resolved[pname] = spec.coerce(supplied[pname])
            except ValueError as exc:
                raise ParamError(f"{derivation.name}.{pname}: {exc}") from exc
        elif spec.required:
            raise ParamError(f"{derivation.name}: missing required parameter {pname!r}")
        else:
            resolved[pname] = spec.default
    return resolved
