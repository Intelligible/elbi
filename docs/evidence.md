# What we have tested, and what we haven't

## Saved answers stay current

**Tested.** `examples/03_stale_skill/demo.py` runs a real server over MCP and fails if any of
these is untrue:

- a new session gets the saved result, without recomputing it
- after the data change, the very next call returns the new answer

It runs in the test suite, and on the built packages before each release is published. Run it
yourself with `uv run examples/03_stale_skill/demo.py`.

A second test, `packages/elbi-cli/tests/test_lifecycle_e2e.py`, follows one saved analysis
and its certificate through eight server processes while its data and code change and change
back. The certificate is served only while the result, code and data it was issued for are.

**Limits.**

- elbi can only see a change it can detect. It hashes files. For SQL it relies on the
  [freshness probe](caching.md) you set.
- A code change reached only by a name computed at run time is not detected.
  [Caching](caching.md) covers what to do about it.
- If a dataset changes while an analysis is reading it, the result can be stored under the
  earlier version of the data.
- The browser app's detail page shows the output from when an agent saved the analysis. It
  does not recompute it.
- The demo uses real prices and an invented portfolio.

## Agents save and reuse work without being asked

**Measured, in one small experiment.** With elbi connected and never mentioned, 0 of 6 Claude
Code sessions saved their analysis. After we moved that guidance to the start of the server's
instructions, 6 of 6 did, and 6 of 6 later sessions reused it.

**Limits.** That was one model in one client, three questions run twice, and made-up data. Six
out of six is consistent with a true rate as low as about 54%. The [method, every trial and
the caveats](https://github.com/Intelligible/elbi/tree/main/benchmark/agent_adoption) are in
the repository.

## Not established

- **That elbi saves time or tokens.** In that experiment agents usually checked a saved
  result with their own code. The times the demo prints are from one small analysis and are
  not a benchmark.
- **That it helps people on their own data.** We have not yet run a study with independent
  users.
- **How it behaves with other agents, or with hundreds of saved analyses.** The experiment
  covered neither.
- **That a verified claim is true.** A `sound` verdict means the claim passed elbi's
  statistical checks on that data. See [certificates](certificates.md).
