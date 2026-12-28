# Do agents save and reuse work in elbi unprompted?

Run on 2026-12-22 with Claude Opus 5.6 in Claude Code 2.1.356, headless. Each trial is two
fresh Claude Code sessions on the same data. elbi is connected in both, and no prompt
mentions elbi, saving or reuse. New rows arrive between the sessions, and the second gets a
related question.

## Results

| Arm | Session 1 saved | Session 2 reused | Session 1 cost | Session 2 cost |
|---|---|---|---|---|
| default | 0 of 6 | nothing to reuse | $0.153 | $0.176 |
| seeded | saved beforehand | 6 of 6 |  | $0.168 |
| claude-md | 6 of 6 | 6 of 6 | $0.225 | $0.135 |
| ai-context | 0 of 6 | nothing to reuse | $0.151 | $0.161 |
| line-first | 6 of 6 | 6 of 6 | $0.226 | $0.159 |
| reordered | 6 of 6 | 6 of 6 | $0.223 | $0.146 |

Costs are means in US dollars. Every trial is in [`results.jsonl`](results.jsonl), with the
tools each session called, its cost and its final answer.

| Arm | What was different |
|---|---|
| `default` | Nothing. elbi with the serving, verification and code-version fixes, and its original instructions. |
| `seeded` | A relevant analysis was already saved. Session 2 only. |
| `claude-md` | One line in the project's `CLAUDE.md` about checking for saved work and saving findings. |
| `ai-context` | The same line in elbi's `ai_context` setting, which came at the end of the server's instructions. |
| `line-first` | The same line at the very start of the server's instructions. |
| `reordered` | The wording and order elbi now uses, with nothing in `CLAUDE.md` or `ai_context`. |

## Why the order matters

Claude Code gave the model about the first 4,096 characters of a server's instructions. We
measured that with a test server whose instructions were numbered markers. elbi's default
guidance is 4,457 characters, so `ai_context` came after the cut. Asked to repeat a codeword
set in `ai_context`, Claude could not see it with the old order, and could with the new one.

## What this measured

- Whether an agent saved an analysis, and whether a later session called a saved one.
- One model in one client, on three questions, each run twice per arm.
- One made-up dataset of 6,000 orders, in one CSV file.

## What it does not establish

- **A rate.** Six out of six in a trial this small is consistent with a true rate as low as
  about 54% (exact 95% interval).
- **That people benefit.** Nobody used the results. The data and the questions are ours.
- **Lower cost.** Agents usually checked a saved result with their own code, and the cost
  differences here are too small and too few to read anything into.
- **Better answers.** We read the session 2 answers in the first three arms against values
  computed directly, and they agreed in every arm, with or without reuse. The answers in the
  last three arms have not been reviewed.
- **Other clients or models.** Their instruction limits and habits may differ.
- **Large projects.** Each project here held one or two saved analyses, so finding the right
  one among many was not tested.

The first three arms were [planned before any run](prereg.md). The others were added after
seeing those results.

## Running it

It needs the `claude` CLI, signed in, and costs about $0.35 a pair. The agent sessions can
run shell commands, so use a machine where that is acceptable.

```bash
uv run python -m benchmark.agent_adoption.run --elbi "$(which elbi)" default:returns:1
uv run python -m benchmark.agent_adoption.report adoption-results.jsonl
```

The recorded results came from an earlier version of this script with the same data,
questions and session settings.
