"""Tests for the /chat endpoint. Fake LLM + saved sample postings, so no API calls.

Run: .venv\\Scripts\\python -m pytest tests -q
"""

import pytest
from fastapi.testclient import TestClient

from app.agent.nodes import clarify
from app.services import adzuna
from app.schemas.request import RequestAssessment
from main import app


@pytest.fixture
def client():
    # a fresh client per test = a fresh "browser" with no cookies
    return TestClient(app)


def assessment(clear, questions=None):
    return RequestAssessment(
        is_clear=clear,
        questions=questions or [],
        interpreted_role="Data Analyst" if clear else "Analyst",
        interpreted_location="Bangalore",
        country_code="in",
    )


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []  # messages the agent sent to the LLM

    def invoke(self, messages):
        self.seen.append(messages)
        return self.replies.pop(0)


def use_fake_llm(monkeypatch, *replies):
    fake = FakeLLM(replies)
    monkeypatch.setattr(clarify, "get_assessor", lambda: fake)
    return fake


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_clear_message_completes_in_one_call(client, monkeypatch):
    use_fake_llm(monkeypatch, assessment(True))

    res = client.post("/chat", json={"message": "Data Analyst, Bangalore"})

    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "completed"
    assert body["result"]["postings_found"] > 0
    assert body["result"]["market_total"] == 634


def test_cookie_remembers_the_chat_without_session_id(client, monkeypatch):
    fake = use_fake_llm(monkeypatch, assessment(False, ["Which kind of analyst?"]), assessment(True))

    first = client.post("/chat", json={"message": "Analyst in Bangalore"})
    assert first.json()["status"] == "needs_input"
    assert first.cookies.get("session_id") == first.json()["session_id"]  # cookie was set

    # no session_id sent: the browser cookie tells the server which chat this is
    second = client.post("/chat", json={"message": "Data analyst"}).json()
    assert second["status"] == "completed"
    assert second["session_id"] == first.json()["session_id"]  # same run, resumed
    assert second["result"]["clarifications"][0]["answer"] == "Data analyst"
    assert "Data analyst" in fake.seen[1][1].content  # the LLM saw the answer


def test_session_id_in_body_still_works(monkeypatch):
    use_fake_llm(monkeypatch, assessment(False, ["Which kind of analyst?"]), assessment(True))
    first = TestClient(app).post("/chat", json={"message": "Analyst in Bangalore"}).json()

    # a different client (no cookie) can continue by sending the session_id itself
    second = TestClient(app).post("/chat", json={"session_id": first["session_id"], "message": "Data analyst"}).json()
    assert second["status"] == "completed"
    assert second["session_id"] == first["session_id"]


def test_free_text_reaches_the_llm(client, monkeypatch):
    fake = use_fake_llm(monkeypatch, assessment(True))
    client.post("/chat", json={"message": "senior data analyst in Bangalore, remote"})
    assert "senior data analyst in Bangalore, remote" in fake.seen[0][1].content


def test_message_after_finished_run_starts_new_session(client, monkeypatch):
    use_fake_llm(monkeypatch, assessment(True), assessment(True))
    first = client.post("/chat", json={"message": "Data Analyst, Bangalore"}).json()
    second = client.post("/chat", json={"message": "Data Analyst, Bangalore"}).json()
    assert second["status"] == "completed"
    assert second["session_id"] != first["session_id"]


def test_unknown_session_starts_a_new_chat(client, monkeypatch):
    use_fake_llm(monkeypatch, assessment(True))
    res = client.post("/chat", json={"session_id": "forgotten-after-restart", "message": "Data Analyst, Bangalore"})
    assert res.status_code == 200
    assert res.json()["session_id"] != "forgotten-after-restart"


def test_reset_starts_a_new_chat(client, monkeypatch):
    use_fake_llm(monkeypatch, assessment(False, ["Which kind of analyst?"]), assessment(True))
    first = client.post("/chat", json={"message": "Analyst in Bangalore"}).json()
    assert first["status"] == "needs_input"

    client.post("/chat/reset")

    # after reset, the message is a NEW request, not the answer to the old question
    second = client.post("/chat", json={"message": "Data Analyst, Bangalore"}).json()
    assert second["session_id"] != first["session_id"]


def test_empty_message_is_rejected(client):
    assert client.post("/chat", json={"message": "   "}).status_code == 422
    assert client.post("/chat", json={}).status_code == 422


def small_talk():
    return RequestAssessment(is_hiring_request=False, is_clear=False,
                             interpreted_role="", interpreted_location="")


def test_hello_five_times_never_searches(client, monkeypatch):
    use_fake_llm(monkeypatch, *[small_talk()] * 5)
    searches = []
    monkeypatch.setattr(adzuna, "load_sample", lambda: searches.append(1) or {"results": []})

    for _ in range(5):
        body = client.post("/chat", json={"message": "hello"}).json()
        assert body["status"] == "reply"
        assert "talent-market assistant" in body["reply"]
        assert body["result"] is None

    assert searches == []  # the job search was never called


def test_still_no_role_after_all_rounds_stops_politely(client, monkeypatch):
    vague = RequestAssessment(is_clear=False, questions=["Which role?"],
                              interpreted_role="", interpreted_location="Bangalore", country_code="in")
    use_fake_llm(monkeypatch, *[vague] * 3)

    client.post("/chat", json={"message": "I want to hire someone in Bangalore"})
    client.post("/chat", json={"message": "idk"})
    last = client.post("/chat", json={"message": "whatever"}).json()

    assert last["status"] == "reply"
    assert "haven't searched anything" in last["reply"]
