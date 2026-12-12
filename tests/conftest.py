"""Shared test setup: runs before every test so no test ever calls Groq or Adzuna for real."""

import pytest

from scout import config, nodes


class AlwaysFailsLLM:
    """Stands in for any LLM a test didn't replace. Nodes then use their fallback path."""

    def invoke(self, messages):
        raise RuntimeError("no real LLM calls in tests")


@pytest.fixture(autouse=True)
def stay_offline(monkeypatch):
    monkeypatch.setattr(config, "JOBS_SOURCE", "sample")
    monkeypatch.setattr(nodes, "get_assessor", lambda: AlwaysFailsLLM())
    monkeypatch.setattr(nodes, "get_planner", lambda: AlwaysFailsLLM())
    monkeypatch.setattr(nodes, "get_fetch_llm", lambda: AlwaysFailsLLM())
