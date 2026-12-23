# 03 · Yesterday's skill vs this morning's bar

1. `./naive.sh`
2. `./elbi.sh`
3. `uv run demo.py`

`skills/risk.md` was written after the August 6, 2026 close and tells an agent
to cut TTD 3%. `fixtures/returns.csv` already has the next morning's bar: TTD
fell 21.9% on an earnings miss. Only one of those answers is allowed to reach
a broker.

`naive.sh` is what a file-backed agent does: read the skill, act on what it
says. `elbi.sh` is the same question asked as a tool -- `run_risk_overlay`
recomputes from whatever is in `fixtures/` right now, over MCP, with no
skill file in between.

`demo.py` checks the whole cycle and exits with an error if any step fails. It
works on a temporary copy that starts without the August 7 bar:

1. A first session asks how much TTD to trim. `cut_range` computes it, with a 90%
   range from 10,000 resamples of the trading days, and elbi saves the result.
2. A new session on a new server process asks again and gets the saved result.
3. The August 7 bar arrives. The next call recomputes before it answers.

Nothing needs to be installed first except `uv`, which fetches `elbi-cli`.

That is the forwardable artifact. If this README needs a diagram, the folder
is too clever.

## About the data

`fixtures/returns.csv` is real: daily closes for TTD, JNJ, PG, and HD from
July 2 through August 7, 2026, via Yahoo Finance's public chart endpoint. TTD's
August 7 drop is a real, reported event (a revenue and EPS miss). The
portfolio in `fixtures/positions.csv` -- the weights, and the choice of these
four names as one book -- is a hypothetical example, not anyone's real
holdings; only the prices are sourced, not the position.

```bash
cd examples/03_stale_skill
uv run pytest             # from the repo root, runs as part of the suite
```
