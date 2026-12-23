# elbi

elbi saves your agent's analyses, updates them when your data change, and tells the agent what the answer was before.

![A question is asked twice. First session: the return rate on discounted orders is 10.9 percentage points higher. Then 280 more orders are recorded as returns, and nobody mentions it. In a new session, the agent with notes repeats 10.9 points higher. The agent with elbi says 0.85 points lower, and that the answer has changed because the data did.](https://raw.githubusercontent.com/Intelligible/elbi/main/docs/assets/demo-answer-changed.gif)

These are quotes from two of our test sessions. [See every result, including what works as well
without elbi](https://github.com/Intelligible/elbi/blob/main/docs/evidence.md#compared-with-notes-and-scripts).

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
