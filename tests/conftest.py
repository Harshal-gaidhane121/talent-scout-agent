"""Shared test setup: runs before every test so no test ever calls Groq or Adzuna for real."""

import pytest

from app import config
from app.agent.nodes import analyse, brief, clarify, followup, search


class AlwaysFailsLLM:
    """Stands in for any LLM a test didn't replace. Nodes then use their fallback path."""

    def invoke(self, messages):
        raise RuntimeError("no real LLM calls in tests")


@pytest.fixture(autouse=True)
def stay_offline(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "JOBS_SOURCE", "sample")
    monkeypatch.setattr(config, "LOG_DIR", str(tmp_path / "logs"))  # test runs don't fill up logs/
    monkeypatch.setattr(config, "SKILL_CACHE_DIR", str(tmp_path / "skills"))  # each test starts with no saved skills
    monkeypatch.setattr(clarify, "get_assessor", lambda: AlwaysFailsLLM())
    monkeypatch.setattr(search, "get_planner", lambda: AlwaysFailsLLM())
    monkeypatch.setattr(search, "get_fetch_llm", lambda: AlwaysFailsLLM())
    monkeypatch.setattr(search, "get_peer_llm", lambda: AlwaysFailsLLM())
    monkeypatch.setattr(analyse, "get_skill_extractor", lambda: AlwaysFailsLLM())
    monkeypatch.setattr(brief, "get_writer", lambda: AlwaysFailsLLM())
    monkeypatch.setattr(followup, "get_answerer", lambda: AlwaysFailsLLM())
    monkeypatch.setattr(clarify, "get_chat_llm", lambda: AlwaysFailsLLM())
