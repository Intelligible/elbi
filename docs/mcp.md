# Serving over MCP

MCP is the one interface, in dev and in production. `elbi mcp` (or
`elbi serve`, which serves the same MCP endpoint alongside a chat UI)
is simply that interface served on your machine.

## What gets exposed

Besides one tool per derivation, `elbi mcp` registers tools for the analysis itself
(the investigate and check tools need bound datasets):

- **Investigate**: `structure_map` (identifiers, derived columns, and candidate
  confounders) and `profile_dataset` (each column's completeness, type, range, and
  common values). The `elbi serve` app's MCP endpoint also exposes
  `describe_warehouse`, `table_schema`, and `sample_rows` (see
  [MCP: let your coding agent see the data](./analytics-as-code.md#mcp-let-your-coding-agent-see-the-data)).
- **Check**: the `verify_*` tools, which test a claim with a method suited to it
  (confounding, Simpson's paradox, equivalence, leakage, missingness, stationarity,
  calibration, difference-in-differences, instrumental variables, regression
  discontinuity, survival, and more), plus `verify_contract` for a
  [data contract](./data-contracts.md).
- **Work**: `run_code` in a sandbox (with `job_status` and `cancel_job` for long runs),
  and `train_model`, `list_models`, `promote_model`, and `predict`.
- **Record and reuse**: `propose_derivation` (see
  [agent-authored derivations](./authoring.md)), `search_derivations`, and
  `delete_derivation`.

For each derivation, the local server registers:

- a **resource** at `elbi://derivation/<name>`, reading current context
  (the `read` capability); and
- a **tool** `run_<name>`, computing and returning the served output (the `run`
  capability).

Each call builds a fresh runner, so the agent always sees a current computation
against your local data bindings.

### Verification tools

Alongside the derivations, the server registers the verification oracle as `verify_*`
tools, one per claim shape, plus `verify`, which runs every check that applies to a
claim's column roles. Each takes a dataset name and the columns the claim is about, and
returns a **sound / unsound / inconclusive** verdict with the checks behind it; see
[Verification](./authoring.md#verification).

## Shaping results for the model

LLM accuracy drops on large inline tables, so a `table` tool does not dump every
row into the model's context. It returns:

- a **preview** as text: the rows that fit the `maxCells` budget (rows x columns,
  a portable proxy for a token budget), with a note of the total when trimmed;
- the full rows in MCP **`structuredContent`**, at zero token cost to the model and
  available to a capable host for rendering or processing; and
- a **`resource_link`** to the derivation's resource, for an out-of-band read of
  the full result.

The resource (`read`) still returns the complete rendering. Tune the budget with
`serve.table(max_cells=…)`; other formats return plain text unchanged.

## Checking an answer's numbers

`verify_citations` checks an answer before it is sent, against the outputs it quotes.
Pass the answer as `text`, and either cite each output in it as `name@hash` or list the
derivations in `derivations`. For a derivation the answer ran with params, pass them in
`params` (`{"by_region": {"region": "west"}}`); a cited one that cannot be served is
listed as not checked. Each one is served through the same cache `run_<name>` uses, and
the report lists:

- every **number**: supported when a served value, rounded to the precision the number
  is written with, equals it (`28.6%` for `0.2857`, but not `28.5%`), with the
  derivation and JSON path it came from; any other number is unsupported;
- every **citation**: current when its hash is a prefix of the version the served value
  was computed under, stale when it is not, unknown when nothing served names it. An
  output's own `source: "<name>@<hash>"` field names its upstream;
- a verdict: **faithful** when every number is supported and every citation current,
  **unfaithful** otherwise, **inconclusive** when the text has no numbers.

A percent may match a fraction times 100; nothing else is converted. Dates, list
markers, footnote marks, confidence levels and the hash in a citation are not read as
numbers. Words are not read at all, so a sign carried by a verb ("fell 21.9%") is
compared by magnitude.

## How long a call can take

A `run_<name>` call returns a cached answer immediately. The first call after the data or
code changes waits for the recompute, so it takes as long as the derivation does; if that
is longer than your client's tool timeout, see
[Long-running analyses](./caching.md#long-running-analyses).

## The audit trail

The serving layer carries an **`AuditSink`** seam, off by default so a local server stays
zero-config. It records one `AuditEvent` per invocation -- the derivation, the
content-addressed version that produced the answer, the params, and the outcome -- with
keys aligned to the OpenTelemetry MCP semantic conventions.

`NullAuditSink` (the default) records nothing. `JsonlAuditSink` appends a durable
one-line-per-event trail. `ChainedJsonlAuditSink` adds tamper-evidence: each line hashes
the one before it, so editing, reordering or dropping a record breaks the chain. Verify
it with `elbi certificate chain`; see
[Verification certificates](./certificates.md#the-audit-log).

A served, certified derivation also carries its signed
[verification certificate](./certificates.md) alongside its result: the tool call's
`structuredContent.certificate` and the resource's `_meta`, so any client can trust and
export what it received without a separate fetch.

A verification is about one output. When the data change and the recomputed output differs
from the one that was checked, the saved checks (the claim, the data contract, or both) run
again on the new output. The certificate is left out, since it was issued for the earlier one.
`structuredContent.verification.status` says what happened:

| Status | Meaning |
|---|---|
| `rechecked` | The new output passes the same checks. |
| `reversed` | It passes them, but the estimated effect now has the opposite sign. A claim names columns and no direction, so both pass. `message` gives both estimates. |
| `failed` | It does not. `message` names each check that did not pass. |
| `outdated` | The checks could not be run again. This includes a data contract saved by elbi 0.2.0 or earlier, which was not stored. Remove the derivation with `delete_derivation` and propose it again. |

The result is still served in every case. With `failed` or `outdated`, a text block starts with
`NOT VERIFIED:`. With `reversed`, one starts with `EFFECT REVERSED:`.

## Connecting a client

`elbi mcp` serves streamable HTTP at `http://localhost:7878/mcp` by
default (`elbi serve` serves the same endpoint at
`http://localhost:7700/mcp`, alongside a chat UI). Point any MCP client at it:

- **MCP Inspector**: `npx @modelcontextprotocol/inspector`, then connect to the
  URL.
- **Claude Desktop / Cursor / your own agent**: add the URL as an MCP server.

## Protocol revisions

Both the 2026-07-28 revision and the earlier handshake revision are served, with
nothing to configure on either side. A client announces which it speaks with the
`MCP-Protocol-Version` header; one that sends no header is served the handshake
revision, so an older client keeps working unchanged.

The 2026-07-28 revision has no `initialize` handshake and no session header: each
request carries its own protocol version and capabilities, and a client reads what the
server supports from `server/discover`. Nothing routes on per-connection state, so a
deployment can answer any request from any replica, with neither sticky routing nor a
shared session store. `elbi mcp` owns its socket and still keeps sessions for
handshake-era clients; the endpoint mounted by `elbi serve` does not.

**Tasks** is deliberately absent: a long tool reports through
`run_code(background=true)` with `job_status` and `cancel_job` instead.

**`ttlMs` / `cacheScope`** are left at the conservative defaults the SDK emits on a
resource read, `ttlMs: 0` and `cacheScope: "private"`, which tell a client to cache
nothing. The revision carries them on resource and list results only, and a
derivation's freshness is content-addressed rather than clock-based, so there is no
duration to publish in their place (see
[Caching](./caching.md#how-staleness-is-detected)).

W3C trace context is honoured. A call carries `traceparent` in its own `_meta` rather
than in an HTTP header, so it survives a transport that is not HTTP, and the server
continues that trace instead of starting a new one: a tool call is a span inside the
caller's trace, not an unattributed gap in the middle of it. The spans leave this
process only when the deployment configures an OTLP endpoint.

The client features the revision deprecates are unused here, so a client needs neither
roots nor sampling to connect.

## Auth

Elbi runs as a single-user application: your machine, your data, no account. There is no
token to issue and no identity to check, and `elbi mcp` serves your own configured data
with nothing to manage. Per the MCP authorization spec, local transport should pull
identity from the environment rather than running a browser flow. Doing nothing is
how this obeys that.

Serving the endpoint to anyone but yourself is a different problem, and this runner does
not try to solve it. Put it behind something that authenticates, or reach it over an SSH
tunnel.
