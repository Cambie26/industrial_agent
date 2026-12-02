"""
A chat page for the agent: the Gradio app the demo video is recorded from.

Launched from a Colab cell with `build_app().launch(share=True)`, which prints
a temporary public link that lasts while the runtime runs. It would also run
unchanged on any Python host. Each answer streams in as it happens, and every tool
call the model makes shows up as a collapsible step above the answer, so a
visitor sees the agent work rather than just the result.

Before touching this, know that:
  - Gradio is in the `[web]` extra and imported inside `build_app` only. The
    helpers above it are plain Python over message dicts, so tests can check
    them without a browser.
  - The page holds no state between requests. Every question builds a fresh
    `Agent` and replays the earlier questions and answers from the chat
    history Gradio passes in, so visitors never share a conversation. Tool
    steps are not replayed - only the text of each question and answer.
  - Any message carrying `metadata` is page furniture (a tool step, a notice,
    an error), not part of the conversation, and is skipped on replay.
  - The question limit and the private API are speed bumps for while the
    share link is live, not protection. A spending limit on the Anthropic
    account is what actually caps the cost.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from functools import lru_cache
from typing import Any

from .agent import MODEL, Agent, build_client
from .data import download, load_failed, load_fleet
from .health import build_baseline
from .tools import FleetTools

# Set this variable on the Space to run a different model than the agent's
# default, without a code change.
MODEL_VARIABLE = "INDUSTRIAL_AGENT_MODEL"

# Per conversation; reloading the page starts a new one.
MAX_QUESTIONS = 10
MAX_QUESTION_CHARACTERS = 1000

# How many visitors' questions run at once; the rest queue.
CONCURRENT_QUESTIONS = 4

TITLE = "Turbofan maintenance agent"
DESCRIPTION = (
    "Ask about a fleet of 100 turbofan engines from the NASA C-MAPSS dataset "
    "(FD001). Claude decides which tools to call; open each step to see what "
    "it asked for and what came back."
)
EXAMPLES = [
    "Which engines need attention?",
    "How worn is unit 76, and what's driving it?",
    "Compare units 34 and 81. Which should be inspected first?",
]

TOO_LONG_NOTICE = (
    f"Please keep questions under {MAX_QUESTION_CHARACTERS} characters."
)
LIMIT_NOTICE = (
    f"This demo allows {MAX_QUESTIONS} questions per conversation. "
    "Reload the page to start a new one."
)


def model_name() -> str:
    """The model to call: the Space's override if set, else the agent default."""
    return os.environ.get(MODEL_VARIABLE) or MODEL


@lru_cache(maxsize=1)
def fleet_tools() -> FleetTools:
    """The fleet tools, built once per process. Downloads the data on first use."""
    download()
    return FleetTools(load_fleet(), build_baseline(load_failed()))


@lru_cache(maxsize=1)
def shared_client() -> Any:
    """One Anthropic client for every visitor. Raises if there is no API key."""
    return build_client()


def message_text(content: Any) -> str:
    """The plain text of a chat message's content.

    Gradio hands content back as a string, a `{"type": "text", ...}` dict or a
    list of those depending on version; anything that isn't text is dropped.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text", ""))
    if isinstance(content, list):
        return "\n".join(filter(None, (message_text(part) for part in content)))
    return ""


def is_conversation(message: dict[str, Any]) -> bool:
    """False for tool steps, notices and errors - anything with metadata."""
    return not message.get("metadata")


def prior_turns(history: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Rebuild the API conversation from the chat history Gradio passes in.

    Returns alternating user and assistant messages. A question with no
    answer (cut off by an error or a notice) is left out with its question.
    """
    turns: list[dict[str, str]] = []
    pending_question: str | None = None

    # Walk the page's messages, pairing each question with the answer after it.
    for message in history:
        if not is_conversation(message):
            continue
        text = message_text(message.get("content")).strip()
        if message.get("role") == "user":
            pending_question = text
        elif message.get("role") == "assistant" and pending_question and text:
            turns += [{"role": "user", "content": pending_question},
                      {"role": "assistant", "content": text}]
            pending_question = None
    return turns


def questions_asked(history: list[dict[str, Any]]) -> int:
    """How many questions the visitor has asked in this conversation."""
    return sum(1 for message in history if message.get("role") == "user")


def notice(text: str, title: str = "Note") -> dict[str, Any]:
    """An open, titled message that sits outside the conversation."""
    return {"role": "assistant", "content": text, "metadata": {"title": title}}


def respond(
    question: str,
    history: list[dict[str, Any]],
    tools: FleetTools | None = None,
    client: Any | None = None,
) -> Iterator[list[dict[str, Any]]]:
    """Answer one question, yielding the growing reply as the agent works.

    Gradio calls this with the first two arguments only; the last two are
    there so tests can pass a fixture fleet and a stub client.

    Args:
        question: str - what the visitor typed.
        history: list[dict] - the conversation so far, as Gradio message dicts.
        tools: FleetTools | None - the fleet to query, or None for the real one.
        client: Any | None - an Anthropic client, or None for the shared one.

    Yields:
        list[dict] - every message of this reply so far: tool steps first,
        then the answer, or a notice if the question was turned away.
    """
    import anthropic

    # Turn away empty, oversized and over-limit questions before any API call.
    if not question.strip():
        return
    if len(question) > MAX_QUESTION_CHARACTERS:
        yield [notice(TOO_LONG_NOTICE)]
        return
    if questions_asked(history) >= MAX_QUESTIONS:
        yield [notice(LIMIT_NOTICE)]
        return

    agent = Agent(
        tools if tools is not None else fleet_tools(),
        client=client if client is not None else shared_client(),
        model=model_name(),
    )
    agent.messages = prior_turns(history)

    reply: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []

    # Turn each agent event into a chat message, re-sending the whole reply
    # each time so the page redraws it as it grows.
    try:
        for event in agent.run(question):
            if event.kind == "tool_call":
                step = {
                    "role": "assistant",
                    "content": "",
                    "metadata": {"title": f"Tool call: {event.text}",
                                 "status": "pending"},
                }
                steps.append(step)
                reply.append(step)
            elif event.kind == "tool_result":
                # Results arrive in call order, so fill the oldest open step.
                open_step = next(step for step in steps
                                 if step["metadata"]["status"] == "pending")
                open_step["content"] = f"```\n{event.text}\n```"
                open_step["metadata"]["status"] = "done"
                if event.detail.get("is_error"):
                    open_step["metadata"]["log"] = "failed"
            elif event.kind == "answer":
                reply.append({"role": "assistant", "content": event.text})
            elif event.kind == "error":
                reply.append(notice(event.text, title="No answer"))
            else:
                continue
            yield reply
    except anthropic.APIError as error:
        reply.append(notice(
            f"The model could not be reached ({type(error).__name__}). "
            "Please try again in a minute.",
            title="Something went wrong",
        ))
        yield reply


def build_app() -> Any:
    """The chat page, ready to `.launch()`.

    Loads the fleet and checks for an API key up front, so a missing secret
    fails in the Space's logs at start-up rather than on the first question.
    """
    import gradio as gr

    fleet_tools()
    shared_client()

    return gr.ChatInterface(
        fn=respond,
        title=TITLE,
        description=f"{DESCRIPTION}\n\nModel: `{model_name()}`",
        examples=EXAMPLES,
        chatbot=gr.Chatbot(height=560, placeholder=DESCRIPTION),
        concurrency_limit=CONCURRENT_QUESTIONS,
        api_visibility="private",
    )
