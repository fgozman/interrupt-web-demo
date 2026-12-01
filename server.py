"""
LangGraph v3 event streaming + interrupt() over the web (FastAPI + Server-Sent Events).

Flow:
  POST /run     -> streams LLM tokens, stops at interrupt(), sends the interrupt payload
  POST /resume  -> resumes the same thread with Command(resume=...), streams again

Run:
  pip install -r requirements.txt
  cp .env.example .env                 # then edit keys/models, see below
  uvicorn server:app --reload
  open http://localhost:8000

Configuration (from .env or the environment):
  LLM_PROVIDER=anthropic               default; uses ANTHROPIC_API_KEY + MODEL
  LLM_PROVIDER=opencode                OpenAI-compatible Zen or Go lane:
    OPENCODE_PLAN=zen|go               which lane (default zen)
    OPENCODE_API_KEY, OPENCODE_MODEL   shared key/model for either lane
    OPENCODE_ZEN_API_KEY, ..._GO_API_KEY, OPENCODE_ZEN_MODEL, ..._GO_MODEL
                                       optional per-lane overrides
    OPENCODE_BASE_URL, OPENCODE_SESSION_ID
                                       optional; Go gets a session header
  LLM_PROVIDER=openai|google|...       any init_chat_model provider + MODEL
  FAKE_LLM=1                           canned replies, no key needed
  LOG_LEVEL=INFO                       DEBUG logs every token; WARNING quiets it
"""

import json
import logging
import os
import time
import warnings
from itertools import cycle
from pathlib import Path
from typing import Literal, TypedDict
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel

# Load .env before make_llm() runs. Real shell env vars take precedence.
load_dotenv(Path(__file__).with_name(".env"), override=False)

# ---------------------------------------------------------------- logging

# Root stays at WARNING so third-party libraries (asyncio, httpx, openai) don't
# flood the console; LOG_LEVEL raises/lowers our own logger only. uvicorn keeps its
# own access log.
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("interrupt_demo")
log.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())


def preview(text: str | None, limit: int = 60) -> str:
    """Shorten free text for logs; keep log lines greppable and PII-light."""
    if not text:
        return ""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "\u2026"

# v3 is beta; silence its "experimental" warning in the server log.
warnings.filterwarnings("ignore", message=".*v3 streaming protocol.*")


# ---------------------------------------------------------------- model

def make_llm() -> BaseChatModel:
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    if os.getenv("FAKE_LLM") == "1":
        provider = "fake"

    if provider == "opencode":
        # OpenCode Zen (pay-as-you-go) and Go (monthly subscription) are two lanes
        # behind ONE credential: same key, different base URL, and Go additionally
        # wants a stable x-opencode-session header per conversation.
        # List model IDs with:  curl https://opencode.ai/zen/v1/models   (Zen)
        #                       curl https://opencode.ai/zen/go/v1/models (Go)
        from langchain_openai import ChatOpenAI

        plan = os.getenv("OPENCODE_PLAN", "zen").lower()
        if plan not in {"zen", "go"}:
            raise RuntimeError(f"OPENCODE_PLAN must be 'zen' or 'go', not {plan!r}.")

        # Per-lane keys/models win, then the shared OPENCODE_* names, so a single
        # key covers both lanes while still allowing a separate one per plan.
        lane = plan.upper()
        api_key = os.getenv(f"OPENCODE_{lane}_API_KEY") or os.getenv("OPENCODE_API_KEY")
        model = os.getenv(f"OPENCODE_{lane}_MODEL") or os.getenv("OPENCODE_MODEL")
        if not api_key or not model:
            raise RuntimeError(
                f"LLM_PROVIDER=opencode (OPENCODE_PLAN={plan}) needs an API key and a "
                f"model: set OPENCODE_{lane}_API_KEY / OPENCODE_API_KEY and "
                f"OPENCODE_{lane}_MODEL / OPENCODE_MODEL (pick a model ID from "
                f"https://opencode.ai/zen{'/go' if plan == 'go' else ''}/v1/models)."
            )

        base_url = os.getenv("OPENCODE_BASE_URL") or (
            "https://opencode.ai/zen/go/v1" if plan == "go" else "https://opencode.ai/zen/v1"
        )

        headers: dict[str, str] = {}
        if plan == "go" or "/zen/go/" in base_url:
            # Go routes and prompt-caches per conversation; a request without this
            # header is rejected with 400 MissingSessionID. Zen ignores it.
            headers["x-opencode-session"] = (
                os.getenv("OPENCODE_SESSION_ID") or f"interrupt-web-demo-{uuid4().hex}"
            )
            headers.setdefault("User-Agent", "interrupt-web-demo/0.1")

        log.info(
            "LLM: opencode lane=%s model=%s base_url=%s key=%s session_header=%s",
            plan, model, base_url, "set" if api_key else "missing",
            "yes" if headers else "no",
        )
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            default_headers=headers or None,
            # GPT models are served on /v1/responses, everything else on
            # /v1/chat/completions.
            use_responses_api=model.startswith("gpt-"),
        )
    if provider == "fake":
        from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
        from langchain_core.messages import AIMessage

        replies = cycle([
            AIMessage("Hi Sam, thanks for your patience. Your refund of $120 has been approved "
                      "and should reach your card within 5 business days."),
            AIMessage("Hi Sam, good news: we've approved your $120 refund. Expect it on your "
                      "card within 5 business days. Sorry for the trouble!"),
        ])
        log.info("LLM: fake (canned replies, no API calls)")
        return GenericFakeChatModel(messages=replies)

    from langchain.chat_models import init_chat_model
    model = os.getenv("MODEL", "anthropic:claude-sonnet-4-6")
    log.info("LLM: provider=%s model=%s", provider, model)
    return init_chat_model(model)


llm = make_llm()


# ---------------------------------------------------------------- graph

class State(TypedDict, total=False):
    request: str
    feedback: str
    draft: str
    status: str


def write_draft(state: State) -> State:
    log.info("node write_draft: enter (%s)",
             "rewrite from reviewer feedback" if state.get("feedback") else "first draft")
    prompt = f"Write a short customer-support email for this request:\n{state['request']}"
    if state.get("feedback"):
        prompt += (f"\n\nPrevious draft:\n{state['draft']}\n\n"
                   f"Reviewer feedback to apply:\n{state['feedback']}")
    log.info("node write_draft: request=%r rewrite=%s feedback=%r",
             preview(state["request"]), bool(state.get("feedback")),
             preview(state.get("feedback")))
    log.debug("node write_draft: prompt %d chars", len(prompt))

    started = time.perf_counter()
    # This LLM call's tokens show up in stream.messages automatically.
    reply = llm.invoke(prompt)
    log.info("node write_draft: %d chars in %.2fs -> draft %d chars",
             len(reply.text), time.perf_counter() - started, len(reply.text))
    return {"draft": reply.text, "feedback": ""}


def human_review(state: State) -> Command[Literal["write_draft", "send"]]:
    # This line prints twice per review: once on entry, once when the node re-runs
    # from the top after resuming. Same draft both times, different interrupt id.
    log.info("node human_review: enter (draft %d chars) - calling interrupt()",
             len(state.get("draft") or ""))

    # Pauses here. The dict below is what the browser receives.
    # NOTE: on resume this node re-runs from the top, so no side effects above this line.
    decision = interrupt({"question": "Send this email?", "draft": state["draft"]})

    action = decision.get("action")
    log.info("node human_review: resumed with action=%r feedback=%r",
             action, preview(decision.get("feedback")))
    if action == "approve":
        return Command(goto="send")
    if action == "edit":
        log.info("node human_review: draft edited by reviewer -> %r",
                 preview(decision["draft"]))
        return Command(goto="send", update={"draft": decision["draft"]})
    # reject -> rewrite with feedback, which will hit this interrupt again
    return Command(goto="write_draft", update={"feedback": decision.get("feedback", "")})


def send(state: State) -> State:
    log.info("node send: enter")
    # Real side effects (send the email, write to DB) belong after the interrupt.
    log.info("node send: delivering draft -> %r", preview(state["draft"]))
    return {"status": "sent"}


builder = StateGraph(State)
builder.add_node("write_draft", write_draft)
builder.add_node("human_review", human_review)
builder.add_node("send", send)
builder.add_edge(START, "write_draft")
builder.add_edge("write_draft", "human_review")
builder.add_edge("send", END)

# InMemorySaver is fine for a demo; use a Postgres/SQLite saver in production
# so paused threads survive restarts and work across multiple workers.
graph = builder.compile(checkpointer=InMemorySaver())
log.debug(
    "graph compiled with InMemorySaver: START -> write_draft -> human_review "
    "-approve/edit-> send -> END, human_review -reject-> write_draft (loop)",
)


# ---------------------------------------------------------------- SSE plumbing

def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


async def run_and_stream(graph_input, thread_id: str, leg: str = "run"):
    """Stream one leg of the run (start or resume) as SSE events."""
    config = {"configurable": {"thread_id": thread_id}}
    started = time.perf_counter()
    tokens = 0
    log.info("[%s] stream start leg=%s", thread_id, leg)
    try:
        stream = await graph.astream_events(graph_input, config, version="v3")

        log.info("returned from astream_events")
        # 1) Token-by-token LLM output (one ChatModelStream per LLM call)
        async for message in stream.messages:
            log.debug("[%s] assistant message start", thread_id)
            yield sse("message_start", {})
            async for delta in message.text:
                tokens += 1
                yield sse("token", {"text": delta})

        # 2) Did we stop at an interrupt?
        #    In the async API these are awaitable METHODS, not properties.
        if await stream.interrupted():
            for intr in await stream.interrupts():
                log.info("[%s] stream paused at interrupt id=%s after %d tokens in %.2fs",
                         thread_id, intr.id, tokens, time.perf_counter() - started)
                yield sse("interrupt", {"id": intr.id, "value": intr.value})
        else:
            state = await stream.output()
            log.info("[%s] stream done leg=%s status=%s %d tokens in %.2fs",
                     thread_id, leg, state.get("status"), tokens,
                     time.perf_counter() - started)
            yield sse("done", {"state": state})
    except Exception as exc:  # surface errors to the UI instead of a dead stream
        # Full traceback server-side, one-line message to the browser.
        log.exception("[%s] stream failed leg=%s after %d tokens in %.2fs",
                      thread_id, leg, tokens, time.perf_counter() - started)
        yield sse("error", {"message": str(exc)})


# ---------------------------------------------------------------- API

app = FastAPI()
STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


class RunBody(BaseModel):
    thread_id: str
    request: str


class ResumeBody(BaseModel):
    thread_id: str
    action: Literal["approve", "edit", "reject"]
    draft: str | None = None      # for "edit"
    feedback: str | None = None   # for "reject"


@app.get("/")
def index():
    log.info("GET / -> index.html")
    return FileResponse(Path(__file__).with_name("index.html"))


@app.post("/run")
def run(body: RunBody):
    log.info("POST /run thread=%s request=%r", body.thread_id, preview(body.request))
    return StreamingResponse(
        run_and_stream({"request": body.request}, body.thread_id, leg="run"),
        media_type="text/event-stream",
        headers=STREAM_HEADERS,
    )


@app.post("/resume")
def resume(body: ResumeBody):
    # Same thread_id as /run. The value passed here is what interrupt() returns.
    decision = body.model_dump(exclude={"thread_id"}, exclude_none=True)
    log.info("POST /resume thread=%s action=%s draft=%r feedback=%r",
             body.thread_id, body.action, preview(body.draft), preview(body.feedback))
    return StreamingResponse(
        run_and_stream(Command(resume=decision), body.thread_id, leg=f"resume:{body.action}"),
        media_type="text/event-stream",
        headers=STREAM_HEADERS,
    )
