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
    assert any("couldn't match Austin, Texas" in q and "United States" in q for q in a.questions)


def test_unsupported_country_is_asked_once_with_names():
    llm_asked = make_assessment(False, ["Which supported market? Options: GB, US, IN."], country="ae")
    a = clarify.check_assessment(llm_asked.model_copy(update={"interpreted_location": "Dubai"}))
    assert len(a.questions) == 1  # the LLM's own market question is replaced, not repeated
    assert a.questions[0].startswith("I couldn't match Dubai to a country I can search.")


def test_no_location_asks_for_a_city():
    a = clarify.check_assessment(make_assessment(False, country=None).model_copy(update={"interpreted_location": ""}))
    assert any("Which city should I search?" in q for q in a.questions)


def test_side_question_is_answered_and_does_not_use_a_round(monkeypatch):
    # round 1: asks the city; the user asks which cities we have; we answer and ask again
    asks_city = make_assessment(False, ["Which city?"], country=None)
    answers_side = asks_city.model_copy(update={"answer_to_user": "I can search any city in India, the UK and more."})
    clear = make_assessment(True)
    use_fake_llm(monkeypatch, asks_city, answers_side, asks_city, clear)
    from fastapi.testclient import TestClient
    from main import app
    client = TestClient(app)

    client.post("/chat", json={"message": "data analyst"})
    second = client.post("/chat", json={"message": "what cities do you have?"}).json()
    third = client.post("/chat", json={"message": "hmm"}).json()
    fourth = client.post("/chat", json={"message": "Austin"}).json()

    assert second["reply"].startswith("I can search any city in India")
    assert third["status"] == "needs_input"  # still asking: the side question didn't use up a round
    assert fourth["status"] == "completed"


def test_unsupported_place_gives_a_clear_stop_message():
    a = make_assessment(False, country=None).model_copy(update={"interpreted_role": "Data Analyst",
                                                              "interpreted_location": "Hong Kong"})
    out = clarify.reply_without_search({"assessment": a, "request": None})
    assert "Hong Kong isn't one of them" in out["reply"] and "Data Analyst" in out["reply"]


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


def test_llm_down_in_chat_says_so_instead_of_searching():
    # conftest makes every LLM fail; a chat message has no separate location field
    from fastapi.testclient import TestClient
    from main import app
    body = TestClient(app).post("/chat", json={"message": "data analyst"}).json()
    assert body["status"] == "reply"
    assert body["reply"] == clarify.BUSY_REPLY


def test_llm_down_with_separate_fields_still_searches():
    # the CLI gives role and location separately, so we can go on with them as typed
    import uuid
    from app.agent.graph import build_graph
    from app.schemas.request import HiringRequest
    out = build_graph().invoke({"request": HiringRequest(role="Data Analyst", location="Bangalore")},
                               {"configurable": {"thread_id": str(uuid.uuid4())}})
    assert out.get("brief") is not None


def test_question_the_llm_missed_is_answered_by_python(monkeypatch):
    asks_city = make_assessment(False, ["Which city?"], country=None)
    use_fake_llm(monkeypatch, asks_city, asks_city)  # the LLM never fills answer_to_user
    from fastapi.testclient import TestClient
    from main import app
    client = TestClient(app)
    client.post("/chat", json={"message": "data analyst"})
    reply = client.post("/chat", json={"message": "what type of city data do u have"}).json()["reply"]
    assert reply.startswith("I can search any city or region in these countries: United Kingdom")


def test_looks_like_question():
    assert clarify.looks_like_question("what type of city data do u have")
    assert clarify.looks_like_question("Austin?")
    assert not clarify.looks_like_question("Austin")
    assert not clarify.looks_like_question("whatever")


def test_unknown_country_keeps_the_llms_city_question():
    # "Texas" with no code yet is not an unsupported country: keep asking which city
    a = make_assessment(False, ["Which city in Texas?"], country=None)
    checked = clarify.check_assessment(a)
    assert checked.questions == ["Which city in Texas?"]
    assert "couldn't match" not in " ".join(checked.questions)


def test_unsupported_country_code_gets_the_plain_message():
    a = make_assessment(False, ["Which city in China?"], country="cn").model_copy(
        update={"interpreted_location": "China"})
    checked = clarify.check_assessment(a)
    assert checked.questions == [clarify.not_covered_question(checked)]


def test_side_question_on_the_last_round_is_still_answered():
    from app import config
    a = make_assessment(False, ["Which city?"], country=None).model_copy(update={"answer_to_user": "I can search..."})
    state = {"assessment": a, "clarify_rounds": config.MAX_CLARIFY_ROUNDS, "side_questions": 0}
    assert route_after_assess(state) == "ask_user"
    state["side_questions"] = config.MAX_SIDE_QUESTIONS
    assert route_after_assess(state) != "ask_user"  # can't go on forever
