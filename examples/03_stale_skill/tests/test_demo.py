"""Runs demo.py, the check a reader or an agent is asked to run for themselves."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent


def test_demo_passes_against_a_real_server() -> None:
    """Saved answer reused by a new server, then replaced as soon as the data move."""
    before = (PROJECT / "fixtures" / "returns.csv").read_text()
    done = subprocess.run(
        [sys.executable, "demo.py"],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.count("PASS") == 6
    # The demo works on a copy, so the fixture other tests read is untouched.
    assert (PROJECT / "fixtures" / "returns.csv").read_text() == before
