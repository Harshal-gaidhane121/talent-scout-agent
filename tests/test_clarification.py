"""Tests for the clarification step. No API key needed: the LLM is replaced by a fake one.

Run: .venv\\Scripts\\python -m pytest tests -q
"""

import uuid

from langgraph.types import Command

from app import config
from app.agent.graph import build_graph
from app.agent.nodes import clarify
from app.agent.routing import route_after_assess
from app.schemas.request import HiringRequest, RequestAssessment


def make_assessment(clear, questions=None, country="us"):
    return RequestAssessment(
        is_clear=clear,
        questions=questions or [],
        interpreted_role="Software Engineer" if clear else "Engineer",
        interpreted_location="Austin, Texas" if clear else "Texas",
        country_code=country,
    )


class FakeLLM:
    """Returns the given assessments one by one, instead of calling Groq."""

    def __init__(self, answers):
        self.answers = list(answers)

    def invoke(self, messages):
        return self.answers.pop(0)


def use_fake_llm(monkeypatch, *answers):
    fake = FakeLLM(answers)
    monkeypatch.setattr(clarify, "get_assessor", lambda: fake)


def new_thread():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


# ---- router ----

def test_router_clear_goes_to_plan():
    state = {"assessment": make_assessment(True), "clarify_rounds": 0}
    assert route_after_assess(state) == "plan_search"


def test_router_unclear_asks_user():
    state = {"assessment": make_assessment(False, ["Which engineering?"]), "clarify_rounds": 0}
    assert route_after_assess(state) == "ask_user"


def test_router_stops_asking_after_max_rounds():
    state = {
        "assessment": make_assessment(False, ["Which engineering?"]),
        "clarify_rounds": config.MAX_CLARIFY_ROUNDS,
    }
    assert route_after_assess(state) == "plan_search"


# ---- our checks on the LLM output ----

def test_unsupported_country_forces_a_question():
    a = clarify.check_assessment(make_assessment(True, country="ae"))  # UAE is not on Adzuna
    assert not a.is_clear
    assert any("country" in q.lower() for q in a.questions)


def test_max_three_questions():
    a = clarify.check_assessment(make_assessment(False, ["q1", "q2", "q3", "q4", "q5"]))
    assert len(a.questions) == 3


# ---- full graph: pause and resume ----

def test_clear_request_does_not_pause(monkeypatch):
    use_fake_llm(monkeypatch, make_assessment(True))
    graph, thread = build_graph(), new_thread()

    out = graph.invoke({"request": HiringRequest(role="Data Analyst", location="Austin")}, thread)

    assert "__interrupt__" not in out
    assert out["clarify_rounds"] == 0


def test_unclear_request_pauses_and_resumes(monkeypatch):
    use_fake_llm(
        monkeypatch,
        make_assessment(False, ["Software, civil or mechanical?", "Whole state or a city?"]),
        make_assessment(True),
    )
    graph, thread = build_graph(), new_thread()

    out = graph.invoke({"request": HiringRequest(role="Engineer", location="Texas")}, thread)
    assert out["__interrupt__"][0].value["questions"][0] == "Software, civil or mechanical?"
    assert graph.get_state(thread).next == ("ask_user",)  # paused at ask_user

    out = graph.invoke(Command(resume=["Software", "Austin"]), thread)  # same thread = resume
    assert "__interrupt__" not in out
    assert out["clarify_rounds"] == 1
    assert [qa.answer for qa in out["clarifications"]] == ["Software", "Austin"]


def test_vague_answers_do_not_loop_forever(monkeypatch):
    unclear = make_assessment(False, ["Which engineering?"])
    use_fake_llm(monkeypatch, *[unclear] * (config.MAX_CLARIFY_ROUNDS + 1))
    graph, thread = build_graph(), new_thread()

    out = graph.invoke({"request": HiringRequest(role="Engineer", location="Texas")}, thread)
    for _ in range(config.MAX_CLARIFY_ROUNDS):
        out = graph.invoke(Command(resume="idk"), thread)

    assert "__interrupt__" not in out
    assert any("still ambiguous" in a for a in out["assumptions"])


def test_one_chat_reply_answers_all_questions():
    qa = clarify.pair_answers(["Which engineering?", "Which city?"], "Software, Austin", 1)
    assert len(qa) == 1
    assert qa[0].question == "Which engineering? | Which city?"
    assert qa[0].answer == "Software, Austin"


# ---- small talk and giving up politely ----

def test_router_small_talk_gets_a_reply():
    state = {"assessment": make_assessment(False).model_copy(update={"is_hiring_request": False})}
    assert route_after_assess(state) == "reply_without_search"


def test_router_out_of_rounds_without_role_stops():
    no_role = make_assessment(False, ["Which role?"]).model_copy(update={"interpreted_role": ""})
    state = {"assessment": no_role, "clarify_rounds": config.MAX_CLARIFY_ROUNDS}
    assert route_after_assess(state) == "reply_without_search"


def test_router_out_of_rounds_without_country_stops():
    state = {"assessment": make_assessment(False, ["Which city?"], country=None),
             "clarify_rounds": config.MAX_CLARIFY_ROUNDS}
    assert route_after_assess(state) == "reply_without_search"


def test_small_talk_ends_without_searching(monkeypatch):
    hello = RequestAssessment(is_hiring_request=False, is_clear=False,
                              interpreted_role="", interpreted_location="")
    use_fake_llm(monkeypatch, hello)
    graph, thread = build_graph(), new_thread()

    out = graph.invoke({"request": HiringRequest(query="hello")}, thread)

    assert "__interrupt__" not in out  # no pause
    assert out["reply"] == clarify.INTRO_REPLY
    assert "postings" not in out  # never reached the search
