"""File and directory inputs: read through the context, versioned by content."""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import pytest

from elbi_core import Artifact, Context, File, Registry, Runner, derivation, serve
from elbi_core.config import DataBindings
from elbi_core.errors import DataBindingError


def _registry() -> tuple[Registry, list[str]]:
    registry = Registry()
    computed: list[str] = []

    @derivation(inputs={"model": File("model")}, serve=serve.text(), registry=registry)
    def model_info(ctx: Context) -> Artifact:
        """What the bound model file holds."""
        model = ctx.input("model")
        computed.append(model.sha256)
        if model.path.is_dir():
            return Artifact.text(model.sha256)
        return Artifact.text(f"{model.path.read_text()}|{model.sha256}")

    return registry, computed


def _runner(registry: Registry, base_dir: Path, binding: str = "model.bin") -> Runner:
    bindings = DataBindings(bindings={"model": binding})
    return Runner(registry, bindings=bindings, base_dir=base_dir)


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def test_compute_reads_the_file_and_its_sha256(tmp_path: Path) -> None:
    (tmp_path / "model.bin").write_bytes(b"weights-v1")
    registry, _ = _registry()

    artifact = _runner(registry, tmp_path).run("model_info")

    assert artifact.value == f"weights-v1|{_sha(b'weights-v1')}"


def test_unchanged_file_is_a_cache_hit_and_changed_bytes_recompute(
    tmp_path: Path,
) -> None:
    model = tmp_path / "model.bin"
    model.write_bytes(b"weights-v1")
    registry, computed = _registry()
    runner = _runner(registry, tmp_path)

    before = runner.data_version("model_info")
    runner.run("model_info")
    runner.run("model_info")
    assert len(computed) == 1

    model.write_bytes(b"weights-v2")
    assert runner.data_version("model_info") != before
    assert runner.run("model_info").value.startswith("weights-v2|")
    assert computed == [_sha(b"weights-v1"), _sha(b"weights-v2")]


def test_a_same_size_copy_that_keeps_the_old_mtime_is_seen(tmp_path: Path) -> None:
    model = tmp_path / "model.bin"
    model.write_bytes(b"weights-v1")
    an_hour_ago = time.time_ns() - 3600 * 10**9
    os.utime(model, ns=(an_hour_ago, an_hour_ago))
    registry, _ = _registry()
    runner = _runner(registry, tmp_path)
    assert runner.run("model_info").value == f"weights-v1|{_sha(b'weights-v1')}"

    # What `cp -p` does: new bytes, same size, same inode, the old mtime put back.
    model.write_bytes(b"weights-v2")
    os.utime(model, ns=(an_hour_ago, an_hour_ago))

    assert runner.run("model_info").value == f"weights-v2|{_sha(b'weights-v2')}"


def _write_tree(root: Path, files: list[tuple[str, bytes]]) -> None:
    for relative, content in files:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def test_directory_version_ignores_creation_order_and_changes_on_rename(
    tmp_path: Path,
) -> None:
    files = [("config.json", b"{}"), ("weights/a.bin", b"aa"), ("weights/b.bin", b"bb")]
    _write_tree(tmp_path / "first", files)
    _write_tree(tmp_path / "second", list(reversed(files)))
    registry, _ = _registry()

    first = _runner(registry, tmp_path, "first").data_version("model_info")
    assert _runner(registry, tmp_path, "second").data_version("model_info") == first

    (tmp_path / "second" / "weights" / "b.bin").rename(
        tmp_path / "second" / "weights" / "c.bin"
    )
    renamed = _runner(registry, tmp_path, "second").data_version("model_info")
    assert renamed != first


def test_a_directory_version_follows_symlinked_directories_but_not_cycles(
    tmp_path: Path,
) -> None:
    _write_tree(tmp_path / "real" / "v1", [("weights.bin", b"aa")])
    model = tmp_path / "model"
    model.mkdir()
    (model / "current").symlink_to(Path("..", "real", "v1"), target_is_directory=True)
    (model / "loop").symlink_to(".", target_is_directory=True)
    registry, _ = _registry()
    runner = _runner(registry, tmp_path, "model")

    before = runner.data_version("model_info")
    (tmp_path / "real" / "v1" / "weights.bin").write_bytes(b"bb")

    assert runner.data_version("model_info") != before


@pytest.mark.parametrize("problem", ["dangling symlink", "unreadable"])
def test_a_file_that_cannot_be_read_is_refused_naming_it(
    tmp_path: Path, problem: str
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    bad = model / "weights.bin"
    if problem == "dangling symlink":
        bad.symlink_to(tmp_path / "gone.bin")
    else:
        bad.write_bytes(b"aa")
        bad.chmod(0)
        if os.access(bad, os.R_OK):
            pytest.skip("this user can read any file")
    registry, computed = _registry()

    with pytest.raises(
        DataBindingError, match="file input 'model' cannot be read"
    ) as excinfo:
        _runner(registry, tmp_path, "model").run("model_info")

    assert bad.name in str(excinfo.value)
    assert computed == []


@pytest.mark.parametrize(
    ("binding", "problem"),
    [
        ({"connection": "sqlite:///x.db", "table": "t"}, "bound to a SQL source"),
        (None, "has no local binding"),
        ("missing.bin", "does not exist"),
    ],
)
def test_a_file_input_needs_an_existing_path(
    tmp_path: Path, binding: object, problem: str
) -> None:
    registry, computed = _registry()
    bindings = {} if binding is None else {"model": binding}
    runner = Runner(
        registry, bindings=DataBindings(bindings=bindings), base_dir=tmp_path
    )

    with pytest.raises(DataBindingError, match=problem):
        runner.run("model_info")
    assert computed == []


def test_a_hash_check_in_compute_refuses_other_bytes_until_they_are_restored(
    tmp_path: Path,
) -> None:
    model = tmp_path / "model.bin"
    model.write_bytes(b"weights-v1")
    validated = _sha(b"weights-v1")
    registry = Registry()
    checked: list[str] = []

    @derivation(inputs={"model": File("model")}, serve=serve.text(), registry=registry)
    def scores(ctx: Context) -> Artifact:
        """Scores from the one model they were validated against."""
        sha256 = ctx.input("model").sha256
        checked.append(sha256)
        if sha256 != validated:
            raise ValueError(f"model {sha256} is not the validated one")
        return Artifact.text("scored")

    runner = _runner(registry, tmp_path)
    runner.run("scores")

    model.write_bytes(b"weights-v2")
    with pytest.raises(ValueError, match="is not the validated one"):
        runner.run("scores")

    model.write_bytes(b"weights-v1")
    assert runner.run("scores").value == "scored"
    assert checked == [_sha(b"weights-v1"), _sha(b"weights-v2")]


@pytest.mark.parametrize("same_mtime", [False, True])
def test_a_file_changed_during_the_run_is_refused_and_not_cached(
    tmp_path: Path, same_mtime: bool
) -> None:
    model = tmp_path / "model.bin"
    model.write_bytes(b"weights-v1")
    if not same_mtime:
        an_hour_ago = time.time_ns() - 3600 * 10**9
        os.utime(model, ns=(an_hour_ago, an_hour_ago))
    (tmp_path / "swap").touch()
    registry = Registry()

    @derivation(inputs={"model": File("model")}, serve=serve.text(), registry=registry)
    def model_text(ctx: Context) -> Artifact:
        """The bound file's text, read after someone swaps it once."""
        path = ctx.input("model").path
        if path.with_name("swap").exists():
            info = path.stat()
            path.write_bytes(b"weights-v2")
            if same_mtime:
                os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
        return Artifact.text(path.read_text())

    runner = _runner(registry, tmp_path)
    with pytest.raises(DataBindingError, match=r"'model'.*changed during the run"):
        runner.run("model_text")

    (tmp_path / "swap").unlink()
    model.write_bytes(b"weights-v1")
    assert runner.run("model_text").value == "weights-v1"
