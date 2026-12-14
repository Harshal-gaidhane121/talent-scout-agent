"""Tests for the token savers: the token counter, the skill cache and the shorter skill prompt.

Run: .venv\\Scripts\\python -m pytest tests -q
"""

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from app.agent.nodes import analyse
from app.schemas.analysis import PostingSkills, SkillBatch
from app.schemas.search import Posting
from app.utils.tokens import TokenCounter


def posting(i, description="We need SQL and Python."):
    return Posting(id=str(i), title="Data Analyst", company="Acme", location="Bangalore",
                   created="2026-12-01T00:00:00Z", description=description)


class CountingLLM:
    """Fake skill extractor that remembers which postings it was asked about."""

    def __init__(self):
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages[-1].content)
        ids = [line.split("]")[0].replace("[id: ", "") for line in messages[-1].content.splitlines()
               if line.startswith("[id: ")]
        return SkillBatch(postings=[PostingSkills(posting_id=i, skills=["SQL"]) for i in ids])


# ---- token counter ----

def test_token_counter_adds_up_every_call():
    counter = TokenCounter()
    for used in (100, 250):
        message = AIMessage(content="ok", usage_metadata={"input_tokens": used, "output_tokens": 10,
                                                          "total_tokens": used + 10})
        counter.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]))
    assert counter.calls == 2 and counter.total == 370
    assert "370 tokens in 2 LLM calls" in counter.summary()


def test_chat_response_reports_tokens():
    from fastapi.testclient import TestClient
    from main import app
    body = TestClient(app).post("/chat", json={"message": "hello"}).json()
    assert "tokens_used" in body  # 0 here: the test LLMs are fakes that use no tokens


# ---- skill cache ----

def test_postings_already_read_are_not_sent_again(monkeypatch):
    fake = CountingLLM()
    monkeypatch.setattr(analyse, "get_skill_extractor", lambda: fake)
    batch = [posting(1), posting(2)]

    first = analyse.extract_skills({"skill_batch": batch, "skill_role": "Data Analyst"})
    second = analyse.extract_skills({"skill_batch": batch + [posting(3)], "skill_role": "Data Analyst"})

    assert len(fake.prompts) == 2
    assert "[id: 3]" in fake.prompts[1] and "[id: 1]" not in fake.prompts[1]  # only the new posting
    assert {p.posting_id for p in second["posting_skills"]} == {"1", "2", "3"}
    assert len(first["posting_skills"]) == 2


def test_fully_cached_batch_makes_no_llm_call(monkeypatch):
    fake = CountingLLM()
    monkeypatch.setattr(analyse, "get_skill_extractor", lambda: fake)
    batch = [posting(1)]
    analyse.extract_skills({"skill_batch": batch})
    out = analyse.extract_skills({"skill_batch": batch})
    assert len(fake.prompts) == 1  # the second run used the saved skills
    assert out["posting_skills"][0].skills == ["SQL"]


def test_failed_batch_is_not_saved():
    # conftest makes the LLM fail, so nothing is saved and the next run tries again
    out = analyse.extract_skills({"skill_batch": [posting(9)]})
    assert "errors" in out
    assert not analyse.skill_file("9").exists()


# ---- shorter prompt ----

def test_skill_prompt_has_no_company_and_no_extra_spaces():
    text = analyse.format_postings([posting(1, "Need   SQL\n\n\nand    Python.")])
    assert text == "[id: 1] Data Analyst\nNeed SQL and Python."
    assert "Acme" not in text
