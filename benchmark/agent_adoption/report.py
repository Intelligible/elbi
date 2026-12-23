"""Tally a results file: python -m benchmark.agent_adoption.report [results.jsonl]."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean


def table(path: Path) -> str:
    """One Markdown row per arm: how many trials saved, and how many reused."""
    trials = [json.loads(line) for line in path.read_text().splitlines()]
    lines = [
        "| Arm | Session 1 saved | Session 2 reused "
        "| Session 1 cost | Session 2 cost |",
        "|---|---|---|---|---|",
    ]
    for arm in dict.fromkeys(t["arm"] for t in trials):
        rows = [t for t in trials if t["arm"] == arm]
        first = [t["session_1"]["cost_usd"] for t in rows if "session_1" in t]
        saved = f"{sum(bool(t['saved']) for t in rows)} of {len(rows)}"
        had = [t for t in rows if t["available_in_session_2"]]
        reused = f"{sum(bool(t['reused']) for t in had)} of {len(had)}"
        second = mean(t["session_2"]["cost_usd"] for t in rows)
        lines.append(
            f"| {arm} | {saved if first else 'saved beforehand'} "
            f"| {reused if had else 'nothing to reuse'} "
            f"| {f'${mean(first):.3f}' if first else ''} | ${second:.3f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    default = Path(__file__).with_name("results.jsonl")
    print(table(Path(sys.argv[1]) if len(sys.argv) > 1 else default))
