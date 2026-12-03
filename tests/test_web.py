"""Chat page tests: the history helpers and `respond`, with a stub client.

No browser, no network, no API key. Gradio is only needed for `build_app`.
"""

from types import SimpleNamespace

import pytest

from industrial_agent import web


def text_block(text):
    return SimpleNamespace(type="text", text=text)


def tool_use_block(name, tool_input, block_id="tu_1"):
    return SimpleNamespace(type="tool_use", name=name, input=tool_input,
                           id=block_id)


def model_reply(content, stop_reason):
    return SimpleNamespace(content=content, stop_reason=stop_reason)


class StubClient:
    """Replays scripted responses and records what it was sent."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.script.pop(0)


def final_reply(question, history, tools, client):
    """The last thing `respond` yielded - what the page ends up showing."""
    replies = list(web.respond(question, history, tools=tools, client=client))
    return replies[-1] if replies else None


def test_message_text_reads_strings_dicts_and_lists():
    assert web.message_text("plain") == "plain"
    assert web.message_text({"type": "text", "text": "dict"}) == "dict"
    assert web.message_text([{"type": "text", "text": "one"},
                             {"type": "file", "file": {}},
                             "two"]) == "one\ntwo"
    assert web.message_text(None) == ""


def test_prior_turns_skips_tool_steps_and_notices():
    history = [
        {"role": "user", "content": "Which engines need attention?"},
        {"role": "assistant", "content": "rank output",
         "metadata": {"title": "Tool call: rank_fleet()"}},
        {"role": "assistant", "content": "Units 76 and 81."},
        {"role": "user", "content": "x" * 5000},
        {"role": "assistant", "content": web.TOO_LONG_NOTICE,
         "metadata": {"title": "Note"}},
        {"role": "user", "content": [{"type": "text", "text": "And unit 76?"}]},
        {"role": "assistant", "content": "Unit 76 is worn."},
    ]
    assert web.prior_turns(history) == [
        {"role": "user", "content": "Which engines need attention?"},
        {"role": "assistant", "content": "Units 76 and 81."},
        {"role": "user", "content": "And unit 76?"},
        {"role": "assistant", "content": "Unit 76 is worn."},
    ]


def test_model_name_prefers_the_space_variable(monkeypatch):
    monkeypatch.delenv(web.MODEL_VARIABLE, raising=False)
    assert web.model_name() == web.MODEL
    monkeypatch.setenv(web.MODEL_VARIABLE, "claude-sonnet-5-5")
    assert web.model_name() == "claude-sonnet-5-5"


def test_tool_call_shows_as_a_finished_step_before_the_answer(tools):
    client = StubClient([
        model_reply([tool_use_block("assess_health", {"unit": 1})], "tool_use"),
        model_reply([text_block("Unit 1 is fine.")], "end_turn"),
    ])
    step, answer = final_reply("How is unit 1?", [], tools, client)

    assert step["metadata"]["title"] == "Tool call: assess_health(unit=1)"
    assert step["metadata"]["status"] == "done"
    assert "Wear index" in step["content"]
    assert answer == {"role": "assistant", "content": "Unit 1 is fine."}


def test_earlier_answers_are_sent_back_to_the_model(tools):
    client = StubClient([model_reply([text_block("Still fine.")], "end_turn")])
    history = [
        {"role": "user", "content": "How is unit 1?"},
        {"role": "assistant", "content": "Unit 1 is fine."},
    ]
    final_reply("And now?", history, tools, client)

    # The agent appends its reply to the same list after the call, so only
    # the first three messages are what the model was sent.
    assert client.calls[0]["messages"][:3] == [
        {"role": "user", "content": "How is unit 1?"},
        {"role": "assistant", "content": "Unit 1 is fine."},
        {"role": "user", "content": "And now?"},
    ]


def test_question_limit_stops_before_calling_the_model(tools):
    client = StubClient([])
    history = [{"role": "user", "content": "q"}] * web.MAX_QUESTIONS
    (only_message,) = final_reply("One more?", history, tools, client)

    assert only_message["content"] == web.LIMIT_NOTICE
    assert client.calls == []


def test_overlong_question_is_turned_away(tools):
    client = StubClient([])
    question = "x" * (web.MAX_QUESTION_CHARACTERS + 1)
    (only_message,) = final_reply(question, [], tools, client)

    assert only_message["content"] == web.TOO_LONG_NOTICE
    assert client.calls == []


def test_blank_question_yields_nothing(tools):
    assert final_reply("   ", [], tools, StubClient([])) is None


def test_build_app_is_a_chat_interface(monkeypatch, tools):
    gradio = pytest.importorskip("gradio")
    monkeypatch.setattr(web, "fleet_tools", lambda handbook_dir=None: tools)
    monkeypatch.setattr(web, "shared_client", lambda: StubClient([]))

    assert isinstance(web.build_app(), gradio.ChatInterface)


def test_handbook_search_step_is_titled_with_its_query():
    title = web.step_title("search_maintenance_docs", {"query": "blade nicks"},
                           'search_maintenance_docs(query="blade nicks")')
    assert title == 'Handbook search: "blade nicks"'
    assert web.step_title("assess_health", {"unit": 1},
                          "assess_health(unit=1)") == "Tool call: assess_health(unit=1)"


def test_cited_sources_match_whole_page_numbers_only(handbook_tools):
    output = handbook_tools.search_maintenance_docs("compressor inspection")

    only_59 = web.cited_sources("Inspect the blades (Ch. 10, p. 10-59).", [output])
    assert only_59 == [("Ch. 10, p. 10-59", "Compressor Inspection")]

    both = web.cited_sources("Wash it (Ch. 10, p. 10-5) and inspect it "
                             "(Ch. 10, p. 10-59).", [output])
    assert [citation for citation, _ in both] == ["Ch. 10, p. 10-59",
                                                  "Ch. 10, p. 10-5"]


def test_cited_sources_ignore_citations_no_search_returned(handbook_tools):
    output = handbook_tools.search_maintenance_docs("compressor inspection")
    assert web.cited_sources("See (Ch. 10, p. 10-99).", [output]) == []


def test_handbook_answer_shows_its_sources_under_it(handbook_tools):
    client = StubClient([
        model_reply([tool_use_block("search_maintenance_docs",
                                    {"query": "compressor inspection"})],
                    "tool_use"),
        model_reply([text_block("Inspect for nicks (Ch. 10, p. 10-59).")],
                    "end_turn"),
    ])
    step, answer, sources = final_reply("What inspection applies?", [],
                                        handbook_tools, client)

    assert step["metadata"]["title"] == 'Handbook search: "compressor inspection"'
    assert not step["content"].startswith("```")
    assert answer["content"] == "Inspect for nicks (Ch. 10, p. 10-59)."
    assert sources["metadata"]["title"] == "Handbook sources"
    assert "**Ch. 10, p. 10-59** - Compressor Inspection" in sources["content"]


def test_sources_list_is_not_replayed_to_the_model(handbook_tools):
    history = [
        {"role": "user", "content": "What inspection applies?"},
        {"role": "assistant", "content": "Inspect for nicks (Ch. 10, p. 10-59)."},
        web.sources_notice([("Ch. 10, p. 10-59", "Compressor Inspection")]),
    ]
    assert web.prior_turns(history)[-1]["content"] == (
        "Inspect for nicks (Ch. 10, p. 10-59).")
