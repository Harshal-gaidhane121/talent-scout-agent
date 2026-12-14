"""Tests for the run log files. No real API calls.

Run: .venv\\Scripts\\python -m pytest tests -q
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from app import config
from app.agent.nodes import clarify
from app.schemas.request import RequestAssessment
from app.utils.run_log import to_plain
from main import app


@pytest.fixture
def client():
    return TestClient(app)


def unclear():
    return RequestAssessment(is_clear=False, questions=["Which kind of engineer?"],
                             interpreted_role="Engineer", interpreted_location="Texas", country_code="us")


def clear():
    return RequestAssessment(is_clear=True, interpreted_role="Data Analyst",
                             interpreted_location="Bangalore", country_code="in")


def log_files():
    return sorted(Path(config.LOG_DIR).glob("*.log"))


def test_paused_and_resumed_run_is_one_log_file(client, monkeypatch):
    replies = [unclear(), clear()]
    monkeypatch.setattr(clarify, "get_assessor", lambda: RunnableLambda(lambda messages: replies.pop(0)))

    client.post("/chat", json={"message": "Engineer, Texas"})
    client.post("/chat", json={"message": "data analyst in Bangalore"})

    files = log_files()
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    for expected in ["NEW RUN, USER ASKED", "STEP ask_user PAUSED", "USER ANSWERED",
                     "STEP write_brief finished", "RUN ENDED WITH STATUS: completed"]:
        assert expected in text
    # steps are written in the order they happened
    assert text.index("STEP intake started") < text.index("STEP ask_user PAUSED") < text.index("USER ANSWERED")


def test_llm_prompt_and_answer_are_logged(client, monkeypatch):
    # a fake chat model, so LangChain sends its usual callbacks like a real one would
    fake_model = FakeListChatModel(responses=["looks like a clear request"])
    assessor = fake_model | RunnableLambda(lambda answer: clear())
    monkeypatch.setattr(clarify, "get_assessor", lambda: assessor)

    client.post("/chat", json={"message": "Data Analyst, Bangalore"})

    text = log_files()[0].read_text(encoding="utf-8")
    assert "LLM CALL from assess_request" in text
    assert "Data Analyst, Bangalore" in text  # the prompt
    assert "looks like a clear request" in text  # the answer
    assert "TOOL search_jobs called with" in text


def test_logs_can_be_turned_off(client, monkeypatch):
    monkeypatch.setattr(config, "SAVE_RUN_LOGS", False)
    monkeypatch.setattr(clarify, "get_assessor", lambda: RunnableLambda(lambda messages: clear()))

    client.post("/chat", json={"message": "Data Analyst, Bangalore"})

    assert log_files() == []


def test_long_lists_are_shortened():
    assert to_plain(list(range(10))) == [0, 1, 2, "... and 7 more (total 10)"]
