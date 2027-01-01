# elbi

<!-- mcp-name: io.github.intelligible/elbi -->

**Your AI should remember what it learns from data, and notice when the data change.**

elbi saves your agent's analyses, reruns them when the data change, and tells the agent what the answer was before.

![An animation. Two agents are asked whether discounted orders are returned more often. Both say yes, by 10.9 points, and both are right. Then 280 orders in orders.csv are corrected, and nobody tells the agents. Asked again, the agent with notes still says yes, 10.9 points more, which is wrong. elbi reruns the analysis on the corrected data, and its agent says no, 0.85 points less, which is right.](https://raw.githubusercontent.com/Intelligible/elbi/main/docs/assets/demo-answer-changed.gif)

| Same question, after the data were corrected | Answer | |
|---|---|---|
| Agent with notes | Discounted orders are returned **more** often, by 10.9 points | Wrong |
| Agent with elbi | Discounted orders are returned **less** often, by 0.85 points. "The answer has changed because the data did." | Right |

This is one pair of our test sessions with Claude Code, on made-up orders. After the correction, 5 of 9 sessions with notes gave an out-of-date answer, and 0 of 9 with elbi. [See the exact words and every result](https://github.com/Intelligible/elbi/blob/main/docs/evidence.md#compared-with-notes-and-scripts).

**Use elbi when** you will ask a question again and the data may have changed by then, or when several agents need the same answer. **You may not need it** for one small file. A line in `CLAUDE.md` telling your agent to rerun its script when the data file changes [worked as well or better in our tests](https://github.com/Intelligible/elbi/blob/main/docs/evidence.md#compared-with-notes-and-scripts).

## This package

The app: a chat surface, a web UI, and an MCP endpoint over your derivations.

Install this if you want the whole thing. `elbi-core` is the SDK on its own and
`elbi-cli` is the command line on its own; this package brings both, plus the server
and the interface.

```bash
uv tool install --python 3.12 elbi
elbi init my-project && cd my-project
elbi serve
```

It builds an ASGI app that:

- answers a question by **authoring a derivation** and streaming the run over
  Server-Sent Events, so the browser sees each tool the model calls and a result it
  could not fabricate;
- **mounts the project's MCP server** at `/mcp`, so one process and one port serve both
  the interface and any agent that connects;
- **serves the built single-page app**, which calls those same endpoints, so the same
  code runs as one local process or as an API behind a separately hosted front end.

Models are reached through [LiteLLM](https://docs.litellm.ai), so any provider it
supports works, and usage and cost are recorded the same way whichever you pick.

Built for one person: your machine, your data, no accounts and no sign-in.

Licensed under [Apache-2.0](https://github.com/Intelligible/elbi/blob/main/LICENSE).
