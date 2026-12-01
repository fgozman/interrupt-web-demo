# interrupt-web-demo

A minimal example of **pausing a LangGraph agent mid-run, streaming that pause to the
browser, and resuming it with a human decision** — using FastAPI and Server-Sent Events
(no WebSockets, no JS build step).

Claude drafts a customer-support email token by token. The graph then hits
`interrupt()` and stops. The UI shows Approve / Edit / Ask-for-changes. The choice is sent
back to the same thread and the graph resumes right where it paused.

## What it demonstrates

- `graph.astream_events(..., version="v3")` with `stream.messages` for incremental LLM tokens
- `interrupt()` / `Command(resume=...)` for human-in-the-loop
- Routing with `Command(goto=..., update=...)` after the interrupt
- Persisting paused threads with a checkpointer (`InMemorySaver`)
- SSE over `fetch` (POST bodies + `EventSource` don't mix)

## Project layout

| File | Purpose |
| --- | --- |
| `server.py` | LangGraph graph, LLM setup, SSE streaming endpoints |
| `index.html` | Single-file UI: live draft, review buttons, event log |
| `.env.example` | Template for API keys and model settings |
| `.env` | Your local config (git-ignored — create it from the example) |
| `pyproject.toml` / `requirements.txt` | Dependencies |
| `uv.lock` | Locked dependency versions (uv) |

## Run

```bash
pip install -r requirements.txt
# or: uv sync && source .venv/bin/activate

cp .env.example .env     # then add your API key
uvicorn server:app --reload
```

Open <http://localhost:8000>.

`.env` is loaded by `server.py` at import time (`python-dotenv`), so no `export`
needed. Variables already set in your shell take precedence over `.env`.

## Configuration

Copy `.env.example` to `.env` and edit it. Only the keys for the provider you pick need
to be filled in.

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | `anthropic` | `anthropic`, `opencode`, or any `init_chat_model` provider |
| `ANTHROPIC_API_KEY` | — | Key for the default provider |
| `MODEL` | `anthropic:claude-sonnet-4-6` | Model string, e.g. `openai:gpt-4o`, `google_genai:gemini-2.5-flash` |
| `OPENCODE_PLAN` | `zen` | `zen` (pay-as-you-go) or `go` (monthly subscription) |
| `OPENCODE_API_KEY` / `OPENCODE_MODEL` | — | Shared credential and model ID for either lane |
| `OPENCODE_ZEN_API_KEY` / `OPENCODE_ZEN_MODEL` | — | Per-lane override for the Zen lane |
| `OPENCODE_GO_API_KEY` / `OPENCODE_GO_MODEL` | — | Per-lane override for the Go lane |
| `OPENCODE_BASE_URL` | per plan | Explicit base URL; overrides `OPENCODE_PLAN` |
| `OPENCODE_SESSION_ID` | random per process | Pinned `x-opencode-session` value for the Go lane |
| `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `GROQ_API_KEY` | — | Keys for other providers |
| `FAKE_LLM` | `0` | `1` = canned replies, no API key needed |

### Without an API key

Set `FAKE_LLM=1` (in `.env` or the shell) to swap the LLM for LangChain's
`GenericFakeChatModel`, which replays a canned email (still streamed token by token):

```bash
FAKE_LLM=1 uvicorn server:app --reload
```

### Choose a different model

Any model string accepted by `init_chat_model` works; install the matching
`langchain-<provider>` package.

```bash
# Anthropic (default)
MODEL=anthropic:claude-sonnet-4-6

# OpenCode Zen — pay-as-you-go against your account balance
LLM_PROVIDER=opencode
OPENCODE_PLAN=zen
OPENCODE_API_KEY=...
OPENCODE_MODEL=...

# OpenCode Go — monthly subscription (or Go Plus / Go Teams)
LLM_PROVIDER=opencode
OPENCODE_PLAN=go
OPENCODE_GO_API_KEY=...
OPENCODE_GO_MODEL=...

# Any other init_chat_model provider
LLM_PROVIDER=openai
MODEL=openai:gpt-4o
OPENAI_API_KEY=...
```

### OpenCode Zen vs Go

Both lanes share one credential — the same key calls either service — so `OPENCODE_PLAN`
is what actually switches between them:

| | Zen | Go |
| --- | --- | --- |
| Base URL | `https://opencode.ai/zen/v1` | `https://opencode.ai/zen/go/v1` |
| Billing | account balance, pay-as-you-go | monthly subscription |
| `x-opencode-session` | ignored | **required** |

Because you may hold two keys (one per workspace or account), the server checks the
per-lane variables first and falls back to the shared ones:
`OPENCODE_GO_API_KEY` → `OPENCODE_API_KEY`, and `OPENCODE_GO_MODEL` → `OPENCODE_MODEL`
(same for `OPENCODE_ZEN_*`).

For `LLM_PROVIDER=opencode`, the server builds a `ChatOpenAI` client pointed at the
resolved base URL:

- It switches to the `/responses` API automatically for `gpt-*` models.
- On the Go lane it sends `x-opencode-session`, which Go uses for routing and prompt
  caching and **rejects with `400 MissingSessionID` if absent**. The value defaults to
  `interrupt-web-demo-<uuid>` per server process; pin it with `OPENCODE_SESSION_ID`, or
  set `OPENCODE_BASE_URL` to a `.../zen/go/v1` URL to force Go behaviour.
- It fails fast at startup when the key or model for the selected plan is missing.

List model IDs with:

```bash
curl https://opencode.ai/zen/v1/models       # Zen
curl https://opencode.ai/zen/go/v1/models    # Go
```

## Logging

Server-side logging goes to stdout via Python's `logging` module under the
`interrupt_demo` logger. Root stays at `WARNING`, so third-party libraries (`asyncio`,
`httpx`, `openai`) don't flood the console — `LOG_LEVEL` controls the app's own logger
(and uvicorn keeps its separate access log).

```text
INFO    interrupt_demo: LLM: opencode lane=go model=deepseek-v4.1-flash base_url=https://opencode.ai/zen/go/v1 key=set session_header=yes
INFO    interrupt_demo: POST /run thread=lg-1 request='Tell Sam their $120 refund is approved'
INFO    interrupt_demo: [lg-1] stream start leg=run
INFO    interrupt_demo: node write_draft: enter (first draft)
INFO    interrupt_demo: node write_draft: request='Tell Sam…' rewrite=False feedback=''
INFO    interrupt_demo: node write_draft: 412 chars in 1.93s -> draft 412 chars
INFO    interrupt_demo: node human_review: enter (draft 412 chars) - calling interrupt()
INFO    interrupt_demo: [lg-1] stream paused at interrupt id=a9f1… after 143 tokens in 2.01s
INFO    interrupt_demo: POST /resume thread=lg-1 action=approve draft='' feedback=''
INFO    interrupt_demo: [lg-1] stream start leg=resume:approve
INFO    interrupt_demo: node human_review: enter (draft 412 chars) - calling interrupt()
INFO    interrupt_demo: node human_review: resumed with action='approve' feedback=''
INFO    interrupt_demo: node send: enter
INFO    interrupt_demo: node send: delivering draft -> 'Subject: Your $120 refund…'
INFO    interrupt_demo: [lg-1] stream done leg=resume:approve status=sent 0 tokens in 0.01s
```

Every node logs an `enter` line first, so you can read the trace as
`enter → detail → result` per node. Note that `human_review` logs `enter` **twice** per
review — once before it pauses, and again when the node re-runs from the top on resume.
Same draft, different interrupt id: that duplicate is the clearest signal that
`interrupt()` re-executes the node rather than continuing after it.

What gets logged:

| Level | Content |
| --- | --- |
| `INFO` | Startup config (provider, lane, model, base URL — never keys), every request to `/`, `/run`, `/resume`, stream start, an `enter` line at the top of every node, per-node detail and results, interrupt ids with token counts and durations, `done` status, failures |
| `DEBUG` | Prompt sizes, each assistant message start, graph compile summary |
| `ERROR` | Exceptions with the full traceback server-side; the browser only receives a one-line `error` event |

Every stream line is prefixed with `[<thread_id>]` so the legs of one email are easy to
follow, and free text goes through `preview()` (truncated, whitespace-collapsed) to keep
lines greppable and keep whole emails and credentials out of the logs.

## How it works

### The graph

Three nodes, five edges. `human_review` is the interrupt point and has **three**
conditional exits: `approve` and `edit` both go to `send`, `reject` goes *backwards* to
`write_draft` — that backward edge is the loop, drawn as the arc on top:

```
              ┌── reject (feedback) ───────┐
              │                            │
              ▼                            │
START ──▶ write_draft ──▶ human_review ⏸ ──┘
                          │
                          ├── approve ──────────────────▶ send ──▶ END
                          └── edit: update={"draft": …} ─▶ send ──▶ END

⏸  interrupt() — the run stops here; POST /resume supplies the return value
↻  reject — re-enters write_draft, re-drafts, and hits the same ⏸ again (loop)
```

Same graph as Mermaid (renders on GitHub):

```mermaid
flowchart TD
    START([START]) --> W[write_draft]
    W --> R{{human_review ⏸ interrupt}}
    R -->|approve| SEND[send]
    R -->|edit · update: draft| SEND
    R -->|reject · update: feedback| W
    SEND --> END([END])
```

| Edge | Kind | Guards |
| --- | --- | --- |
| `START → write_draft` | fixed | — |
| `write_draft → human_review` | fixed | — |
| `human_review → write_draft` | `Command(goto=…)` | **`reject`** — the loop |
| `human_review → send` | `Command(goto=…)` | `approve` (unchanged draft), `edit` (`update={"draft": …}`) |
| `send → END` | fixed | — |

```python
def human_review(state: State):
    decision = interrupt({"question": "Send this email?", "draft": state["draft"]})
    if decision["action"] == "approve":
        return Command(goto="send")
    if decision["action"] == "edit":
        return Command(goto="send", update={"draft": decision["draft"]})
    return Command(goto="write_draft", update={"feedback": decision.get("feedback", "")})
```

> **Note:** on resume the node re-runs from the top, so keep side effects *after* the
> `interrupt()` call.

### The endpoints

`POST /run` — starts a run, returns `text/event-stream`:

```json
{ "thread_id": "<uuid>", "request": "Tell Sam their $120 refund is approved" }
```

`POST /resume` — resumes the same `thread_id`:

```json
{ "thread_id": "<uuid>", "action": "approve" }
{ "thread_id": "<uuid>", "action": "edit",   "draft": "..." }
{ "thread_id": "<uuid>", "action": "reject", "feedback": "Make it warmer" }
```

The resume body (minus `thread_id`) becomes the value returned by `interrupt()`.

### SSE events

| Event | Payload | Meaning |
| --- | --- | --- |
| `message_start` | `{}` | A new LLM message begins; clear the draft |
| `token` | `{"text": "Hi"}` | Incremental text delta |
| `interrupt` | `{"id": "...", "value": {...}}` | Graph paused; `value` is the `interrupt()` payload |
| `done` | `{"state": {...}}` | Run finished normally |
| `error` | `{"message": "..."}` | Exception surfaced to the UI |

In the async API, `stream.interrupted()`, `stream.interrupts()`, and `stream.output()` are
**awaitable methods**, not properties.

## UI notes

- The draft renders as the email itself, with a blinking caret while tokens stream.
- On `interrupt`, the authoritative draft is re-read from graph state rather than trusting
  accumulated tokens.
- A collapsible "Stream events" panel logs every SSE frame — handy for debugging.
- The page is dependency-free: system/Google fonts, CSS variables, automatic dark mode,
  `prefers-reduced-motion` support.

## Production caveats

- `InMemorySaver` loses paused threads on restart and doesn't work across multiple
  workers. Use a Postgres/SQLite saver.
- Logs are stdout-only with no rotation or request ids beyond `thread_id`; ship them to
  your platform's log collector for anything long-lived.
- `thread_id` comes from the browser; add auth and derive the thread from the session.
- v3 event streaming is currently beta; the server silences its experimental warning.
- `.env` holds secrets and is git-ignored; commit `.env.example` instead, never real keys.
- `LLM_PROVIDER=opencode` fails fast at startup if `OPENCODE_API_KEY` or
  `OPENCODE_MODEL` (or the per-lane pairs) is missing for the selected `OPENCODE_PLAN`.
- The Go lane is meant for coding-agent traffic; keep a stable `OPENCODE_SESSION_ID` per
  conversation if you care about prompt-cache affinity.
- Add a timeout/cleanup for threads that are paused forever.
