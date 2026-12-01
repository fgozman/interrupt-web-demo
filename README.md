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
| `pyproject.toml` / `requirements.txt` | Dependencies |
| `uv.lock` | Locked dependency versions (uv) |

## Run

```bash
pip install -r requirements.txt
# or: uv sync && source .venv/bin/activate

export ANTHROPIC_API_KEY=sk-...
uvicorn server:app --reload
```

Open <http://localhost:8000>.

### Without an API key

Set `FAKE_LLM=1` to swap Claude for LangChain's `GenericFakeChatModel`, which replays a
canned email (still streamed token by token):

```bash
FAKE_LLM=1 uvicorn server:app --reload
```

### Choose a different model

```bash
MODEL=openai:gpt-4o uvicorn server:app --reload
```

Any model string accepted by `init_chat_model` works; install the matching
`langchain-<provider>` package.

## How it works

### The graph

```
START → write_draft → human_review → send → END
                          │
                          └─(reject)→ write_draft   (loops back to the interrupt)
```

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
- `thread_id` comes from the browser; add auth and derive the thread from the session.
- v3 event streaming is currently beta; the server silences its experimental warning.
- Add a timeout/cleanup for threads that are paused forever.
