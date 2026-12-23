# Plan

Written on 2026-12-22 before any run. Arm names are updated to match the results.

Pairs of fresh Claude Code sessions on the same data. Session 2 asks a related question
after new rows arrive. elbi is connected in every session. No prompt mentions elbi, saving or
reuse.

Arms:

- `default`: elbi connected, nothing else.
- `seeded`: a saved derivation answering the session 2 question already exists; session 2
  only.
- `claude-md`: as `default`, plus one line in the project's `CLAUDE.md`.

Primary measures: the share of session 1 runs that save a derivation, and the share of
session 2 runs that call a saved derivation when one exists. Secondary: any elbi call, cost,
turns, and whether the answer matches the value computed directly from the session 2 data.

Three questions with two repetitions per arm. Too small to estimate rates; enough to tell
"never" from "usually".

## Added after seeing the first results

Can elbi carry the line itself, with nothing in the user's `CLAUDE.md`?

- `ai-context`: the line set as `ai_context`, which elbi appended to its instructions.
- `line-first`: the line at the very start of the instructions.
- `reordered`: the wording and order proposed for release.
