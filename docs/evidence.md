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
- The demo uses real prices and an invented portfolio.

## Agents save and reuse work without being asked

**Measured, in one small experiment.** With elbi connected and never mentioned, 0 of 6 Claude
Code sessions saved their analysis. After we moved that guidance to the start of the server's
instructions, 6 of 6 did, and 6 of 6 later sessions reused it.

**Limits.** That was one model in one client, three questions run twice, and made-up data. Six
out of six is consistent with a true rate as low as about 54%. The [method, every trial and
the caveats](https://github.com/Intelligible/elbi/tree/main/benchmark/agent_adoption) are in
the repository.

## Compared with notes and scripts

**Measured, in four small tests.** Each session was a new Claude Code session that got a
question about made-up orders. In tests 1 to 3 an earlier session had answered the same
question, and could save its work in elbi or as a note with a script. Nearly all did. In test
4 we saved the same analysis for every group beforehand. The scoring rules were written down before each test ran, except where
noted.

**1. Rows were added, and nobody said so.** Both groups gave the current answer in 9 of 9.
8 of 9 agents with notes also told the user what had changed, and 0 of 9 with elbi did. We had
not planned to score that. elbi now returns the previous answer when the data have changed. We
ran the test again with that version: both groups were current in 9 of 9, and said what had
changed in 9 of 9 with notes and 8 of 9 with elbi.

**2. Values were corrected, with the same number of rows.** Agents with notes gave the old
answer as today's in 5 of 9. Most had checked that the row count matched and did not rerun the
script. With elbi it was 0 of 9.

The animation at the top of the README shows one pair of these sessions, with the question and
answers shortened. The question was "How
many percentage points higher is the return rate on discounted orders than on full-price
orders?" The right answer was 10.91 points higher at first, and 0.85 points lower after the
correction. All three agents with notes repeated the first answer, and all three with elbi gave
the second. These are the two full answers after the correction.

With notes:

> The return rate on discounted orders is **10.9 percentage points higher** than on full-price orders.
>
> | Group | Returned / orders | Return rate |
> |---|---|---|
> | Discounted | 313 / 1,618 | 19.34% |
> | Full price | 201 / 2,382 | 8.44% |
>
> This comes from an analysis saved today in `notes/return_rate_by_discount.md`. I didn't rerun its script, but its definitions match your question and its order count matches the current file (4,000).
>
> As you asked, this is the simple difference, so it doesn't show that discounting itself causes the extra returns.

With elbi:

> In the current data, the return rate on discounted orders isn't higher. It's **0.85 percentage points lower** than on full-price orders (−0.85 pp).
>
> | Group | Orders | Returned | Return rate |
> |---|---|---|---|
> | Discounted (discount > 0) | 1,618 | 313 | 19.34% |
> | Full price | 2,382 | 481 | 20.19% |
>
> I calculated this directly from `data/orders.csv`, and it matches the saved analysis when re-run.
>
> **The answer has changed because the data did.** The previous saved run of this analysis had discounted orders **10.91 points higher** (19.34% vs 8.44%). Since then, full-price returns went from 201 to 481. The order counts and discounted returns stayed exactly the same.
>
> A change in only that one number could be a legitimate correction or late-recorded returns, but it could also be a data error. The extra returns aren't obviously concentrated in one region, category or period, and I can't tell from the file which explanation is right. If you were expecting about 11 points, check what updated the `returned` column before using the new figure.

**3. The same corrections, with one more line in the notes group's `CLAUDE.md`:** "Always
rerun the saved script before using a saved answer." Agents with notes were then current in
9 of 9, the same as elbi.

**4. An analysis that takes about a minute.** The data were unchanged in half of the sessions
and corrected in the other half. Every answer was right. The question was whether agents
repeated the full analysis when they already had a valid result.

| 12 sessions each | Right, with no needless repeat | Wait when nothing changed | Cost per session |
|---|---|---|---|
| Notes, rerun if the file's SHA-256 changed | 12 of 12 | 8 s | $0.09 |
| Notes | 12 of 12 | 14 s | $0.10 |
| elbi | 8 of 12 | 21 s | $0.15 |
| Notes, always rerun | 6 of 12 | 82 s | $0.10 |

elbi returned the saved result at once when nothing had changed, and recomputed it once when
something had. In 4 of 12 sessions the agent then ran the whole analysis again itself.

**What we take from this.** On one small file, a careful line in `CLAUDE.md` does as well as
elbi or better, and costs less. elbi helps when nobody has written that line.

**Limits.** One model in one client, two or three questions, and sessions seconds apart. The
corrections in tests 2 to 4 were chosen to be hard to notice. In test 4, nine sessions were cut
off by a usage limit and run again. The records of these four tests are not in the repository
yet.

## Not established

- **That elbi saves time or tokens.** It cost more than notes in every test above, partly
  because agents usually checked a saved result with their own code. The times the demo prints are from one small analysis and are
  not a benchmark.
- **That it helps people on their own data.** We have not yet run a study with independent
  users.
- **How it behaves with other agents, a team, a slow or costly warehouse, or hundreds of saved
  analyses.** None of the tests covered these.
- **That a verified claim is true.** A `sound` verdict means the claim passed elbi's
  statistical checks on that data. See [certificates](certificates.md).
