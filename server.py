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
  LLM_PROVIDER=opencode                OpenAI-compatible; OPENCODE_API_KEY + OPENCODE_MODEL
  LLM_PROVIDER=openai|google|...       any init_chat_model provider + MODEL
  FAKE_LLM=1                           canned replies, no key needed
"""

import json
import os
import warnings
from itertools import cycle
from pathlib import Path
from typing import Literal, TypedDict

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

# v3 is beta; silence its "experimental" warning in the server log.
warnings.filterwarnings("ignore", message=".*v3 streaming protocol.*")


# ---------------------------------------------------------------- model

def make_llm() -> BaseChatModel:
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    if os.getenv("FAKE_LLM") == "1":
        provider = "fake"

    if provider == "opencode":
        # OpenCode Zen (pay-per-use) or Go (subscription) via its OpenAI-compatible API.
        # List model IDs with:  curl https://opencode.ai/zen/v1/models
        from langchain_openai import ChatOpenAI

        api_key = os.getenv("OPENCODE_API_KEY")
        model = os.getenv("OPENCODE_MODEL")
        if not api_key or not model:
            raise RuntimeError(
                "LLM_PROVIDER=opencode needs OPENCODE_API_KEY and OPENCODE_MODEL "
                "(pick a model ID from https://opencode.ai/zen/v1/models)."
            )
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            # Zen: https://opencode.ai/zen/v1   Go: https://opencode.ai/zen/go/v1
            base_url=os.getenv("OPENCODE_BASE_URL", "https://opencode.ai/zen/v1"),
            # Zen serves GPT models on /v1/responses, everything else on /chat/completions.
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
        return GenericFakeChatModel(messages=replies)

    from langchain.chat_models import init_chat_model
    return init_chat_model(os.getenv("MODEL", "anthropic:claude-sonnet-4-6"))


llm = make_llm()


# ---------------------------------------------------------------- graph

class State(TypedDict, total=False):
    request: str
    feedback: str
    draft: str
    status: str


def write_draft(state: State) -> State:
    prompt = f"Write a short customer-support email for this request:\n{state['request']}"
    if state.get("feedback"):
        prompt += (f"\n\nPrevious draft:\n{state['draft']}\n\n"
                   f"Reviewer feedback to apply:\n{state['feedback']}")
    # This LLM call's tokens show up in stream.messages automatically.
    reply = llm.invoke(prompt)
    return {"draft": reply.text, "feedback": ""}


def human_review(state: State) -> Command[Literal["write_draft", "send"]]:
    # Pauses here. The dict below is what the browser receives.
    # NOTE: on resume this node re-runs from the top, so no side effects above this line.
    decision = interrupt({"question": "Send this email?", "draft": state["draft"]})

    action = decision.get("action")
    if action == "approve":
        return Command(goto="send")
    if action == "edit":
        return Command(goto="send", update={"draft": decision["draft"]})
    # reject -> rewrite with feedback, which will hit this interrupt again
    return Command(goto="write_draft", update={"feedback": decision.get("feedback", "")})


def send(state: State) -> State:
    # Real side effects (send the email, write to DB) belong after the interrupt.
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


# ---------------------------------------------------------------- SSE plumbing

def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


async def run_and_stream(graph_input, thread_id: str):
    """Stream one leg of the run (start or resume) as SSE events."""
    config = {"configurable": {"thread_id": thread_id}}
    try:
        stream = await graph.astream_events(graph_input, config, version="v3")

        # 1) Token-by-token LLM output (one ChatModelStream per LLM call)
        async for message in stream.messages:
            yield sse("message_start", {})
            async for delta in message.text:
                yield sse("token", {"text": delta})

        # 2) Did we stop at an interrupt?
        #    In the async API these are awaitable METHODS, not properties.
        if await stream.interrupted():
            for intr in await stream.interrupts():
                yield sse("interrupt", {"id": intr.id, "value": intr.value})
        else:
            yield sse("done", {"state": await stream.output()})
    except Exception as exc:  # surface errors to the UI instead of a dead stream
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
    return FileResponse(Path(__file__).with_name("index.html"))


@app.post("/run")
def run(body: RunBody):
    return StreamingResponse(
        run_and_stream({"request": body.request}, body.thread_id),
        media_type="text/event-stream",
        headers=STREAM_HEADERS,
    )


@app.post("/resume")
def resume(body: ResumeBody):
    # Same thread_id as /run. The value passed here is what interrupt() returns.
    decision = body.model_dump(exclude={"thread_id"}, exclude_none=True)
    return StreamingResponse(
        run_and_stream(Command(resume=decision), body.thread_id),
        media_type="text/event-stream",
        headers=STREAM_HEADERS,
    )
