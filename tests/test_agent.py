from types import SimpleNamespace

import pytest
from conftest import ScriptedLLM

from docpilot.graph import NOT_FOUND, DocPilot


def test_answers_with_citation(store):
    out = DocPilot(ScriptedLLM(), store).ask("How many days of paid annual leave do employees get?")
    assert "[1]" in out["answer"]
    assert out["sources"] and out["sources"][0]["source"] == "employee_handbook.md"
    assert out["grounded"] and out["rewrites"] == 0
    assert out["trace"][0] == "route: retrieve"


def test_small_talk_skips_retrieval(store):
    llm = ScriptedLLM()
    out = DocPilot(llm, store).ask("hello there")
    assert out["route"] == "direct" and out["sources"] == []
    assert not any(c.startswith("You check which") for c in llm.calls)


def test_rewrites_then_recovers(store):
    # First search is graded useless, so the agent rewrites the query and searches again.
    llm = ScriptedLLM(rewrite_to="NX-200 robot payload capacity kg", reject_first_grade=True)
    out = DocPilot(llm, store).ask("What payload can the NX-200 robot carry?")
    assert out["rewrites"] == 1
    assert "rewrote query -> 'NX-200 robot payload capacity kg'" in out["trace"]
    assert out["sources"] and out["sources"][0]["source"] == "product_spec_nx200.md"
    assert "[1]" in out["answer"]


def test_gives_up_cleanly_when_nothing_relevant(store):
    out = DocPilot(ScriptedLLM(rewrite_to="quarterly stock ticker symbol"), store, max_rewrites=2) \
        .ask("What is the stock ticker symbol?")
    assert out["answer"] == NOT_FOUND
    assert out["rewrites"] == 2 and out["sources"] == []


def test_ungrounded_answer_is_regenerated_once(store):
    llm = ScriptedLLM(ungrounded_first=True)
    out = DocPilot(llm, store).ask("What payload can the NX-200 robot carry?")
    assert out["grounded"]
    assert sum(c.startswith("Answer the question") for c in llm.calls) == 2
    assert "not grounded, retrying" in out["trace"]


class OddChecker(ScriptedLLM):
    """The grounding check gives `reply` for its first `times` calls."""

    def __init__(self, reply, times):
        super().__init__()
        self.reply, self.times = reply, times

    def invoke(self, prompt):
        out = super().invoke(prompt)
        if prompt.startswith("Check whether") and self.times:
            self.times -= 1
            return SimpleNamespace(content=self.reply)
        return out


@pytest.mark.parametrize("reply", ["Looks good to me!", "{}", '{"grounded": tru'])
def test_unreadable_grounding_check_is_not_a_pass(store, reply):
    llm = OddChecker(reply, times=99)
    out = DocPilot(llm, store).ask("What payload can the NX-200 robot carry?")
    assert out["grounded"] is False and "[1]" in out["answer"]
    assert out["trace"][-1] == "grounding not checked: unreadable reply"
    assert sum(c.startswith("Answer the question") for c in llm.calls) == 1  # no pointless regeneration


def test_unreadable_grounding_check_is_retried_once(store):
    out = DocPilot(OddChecker("Looks good to me!", times=1), store).ask("What payload can the NX-200 robot carry?")
    assert out["grounded"] is True


def test_the_string_false_is_not_grounded(store):
    llm = OddChecker('{"grounded": "false"}', times=99)
    assert DocPilot(llm, store).ask("What payload can the NX-200 robot carry?")["grounded"] is False


def test_factual_questions_always_retrieve(store):
    # regression test: the old LLM router answered questions like these from general knowledge
    llm = ScriptedLLM()
    for q in ["What is the approximate turbine entry temperature of a gas turbine?",
              "Hi, what is the leave policy?", "hello, how many days of leave do I get",
              "Thanks, and what's the refund window?"]:
        assert DocPilot(llm, store).ask(q)["route"] == "retrieve"


def test_small_talk_detection():
    from docpilot.graph import is_small_talk

    assert all(is_small_talk(m) for m in ["hi", "Hello there!", "thanks so much", "what can you do?", "Thank you."])
    questions = ["hi, what's the refund policy?", "Who is the CEO?", "help me find the SLA"]
    assert not any(is_small_talk(m) for m in questions)


def test_parse_json_adds_a_closing_bracket_the_model_left_out():
    # gpt-oss-20b ends lists like this often; the plan is fine and used to be thrown away
    from docpilot.llm import parse_json

    reply = '{"relevant": ["What is MCP?", "Why use \\"it\\" [now]?"}'
    assert parse_json(reply, None) == {"relevant": ["What is MCP?", 'Why use "it" [now]?']}
    assert parse_json('{"a": {"b": [1, 2}}', None) == {"a": {"b": [1, 2]}}
    assert parse_json('[{"a": 1}, {"a": 2}]', None) == [{"a": 1}, {"a": 2}]
    assert parse_json("no json here", "default") == "default"
    assert parse_json('{"a": tru}', "default") == "default"


def test_citations_in_gpt_oss_brackets_are_rewritten():
    from docpilot.llm import plain_citations

    assert plain_citations("It carries **600 kg**\u202f【1】.") == "It carries **600 kg** [1]."
    assert plain_citations("Two sources【2†L3-L5】【3】 and [4].") == "Two sources [2] [3] and [4]."
