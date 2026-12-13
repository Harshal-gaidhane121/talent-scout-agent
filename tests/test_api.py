"""Tests for the /chat endpoint. Fake LLM + saved sample postings, so no API calls.

Run: .venv\\Scripts\\python -m pytest tests -q
"""

from fastapi.testclient import TestClient

from app.agent.nodes import clarify
from app.schemas.request import RequestAssessment
from main import app

client = TestClient(app)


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


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_clear_message_completes_in_one_call(monkeypatch):
    use_fake_llm(monkeypatch, assessment(True))

    res = client.post("/chat", json={"message": "Data Analyst, Bangalore"})

    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "completed"
    assert body["result"]["postings_found"] > 0
    assert body["result"]["market_total"] == 634


def test_vague_message_asks_then_resumes_with_answer(monkeypatch):
    fake = use_fake_llm(monkeypatch, assessment(False, ["Which kind of analyst?"]), assessment(True))

    first = client.post("/chat", json={"message": "Analyst in Bangalore"}).json()
    assert first["status"] == "needs_input"
    assert first["questions"] == ["Which kind of analyst?"]

    second = client.post("/chat", json={"session_id": first["session_id"], "message": "Data analyst"}).json()
    assert second["status"] == "completed"
    assert second["session_id"] == first["session_id"]  # same run, resumed
    assert second["result"]["clarifications"][0]["answer"] == "Data analyst"
    # the second LLM call must include the user's answer
    assert "Data analyst" in fake.seen[1][1].content


def test_free_text_reaches_the_llm(monkeypatch):
    fake = use_fake_llm(monkeypatch, assessment(True))
    client.post("/chat", json={"message": "senior data analyst in Bangalore, remote"})
    assert "senior data analyst in Bangalore, remote" in fake.seen[0][1].content


def test_message_after_finished_run_starts_new_session(monkeypatch):
    use_fake_llm(monkeypatch, assessment(True), assessment(True))
    first = client.post("/chat", json={"message": "Data Analyst, Bangalore"}).json()
    second = client.post("/chat", json={"session_id": first["session_id"], "message": "Data Analyst, Bangalore"}).json()
    assert second["status"] == "completed"
    assert second["session_id"] != first["session_id"]


def test_unknown_session_is_404():
    res = client.post("/chat", json={"session_id": "does-not-exist", "message": "hello"})
    assert res.status_code == 404


def test_empty_message_is_rejected():
    assert client.post("/chat", json={"message": "   "}).status_code == 422
    assert client.post("/chat", json={}).status_code == 422
