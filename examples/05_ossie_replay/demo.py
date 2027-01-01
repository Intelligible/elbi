"""Check an Ossie metric's reuse and refresh over MCP."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path

from standalone import replay

HERE = Path(__file__).resolve().parent


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp) / "project"
        shutil.copytree(
            HERE, project, ignore=shutil.ignore_patterns(".elbi", "__pycache__")
        )
        asyncio.run(replay(project))
