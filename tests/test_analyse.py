"""Tests for the analysis step: pay, skills and demand maths, the parallel skill batches. No API calls.

Run: .venv\\Scripts\\python -m pytest tests -q
"""

import uuid
from datetime import datetime, timezone

from langgraph.types import Send

from app import config
from app.agent.graph import build_graph
from app.agent.nodes import analyse, clarify
from app.agent.routing import after_fetch
from app.schemas.analysis import PostingSkills, SkillBatch
from app.schemas.request import HiringRequest, RequestAssessment
from app.schemas.search import Posting, SearchPlan
from app.utils import stats


def posting(id, salary_min=None, salary_max=None, predicted=False, company="Acme", created="2026-12-10T00:00:00Z"):
    return Posting(id=id, title="Data Analyst", company=company, location="Bangalore", created=created,
                   salary_min=salary_min, salary_max=salary_max, salary_is_predicted=predicted)


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def invoke(self, messages):
        return self.reply


# ---- confidence ----

def test_confidence_levels():
    assert stats.confidence_for(30) == "high"
    assert stats.confidence_for(29) == "medium"
    assert stats.confidence_for(10) == "medium"
    assert stats.confidence_for(9) == "low"


def test_peer_cities_lower_confidence_one_level():
    assert stats.confidence_for(50, used_peer_cities=True) == "medium"
    assert stats.confidence_for(15, used_peer_cities=True) == "low"


# ---- pay ----

def test_yearly_pay_uses_midpoint_and_skips_estimates():
    assert stats.yearly_pay(posting("1", 800000, 1000000)) == 900000
    assert stats.yearly_pay(posting("2", 600000, None)) == 600000
    assert stats.yearly_pay(posting("3", 800000, 1000000, predicted=True)) is None
    assert stats.yearly_pay(posting("4")) is None


def test_salary_stats_median_and_range():
    postings = [posting(str(i), pay, pay) for i, pay in enumerate([400000, 600000, 800000, 1000000, 5000000])]
    postings.append(posting("no-pay"))

    s = stats.salary_stats(postings, "INR")

    assert s.postings_with_salary == 5
    assert s.median == 800000  # the one very high salary doesn't pull the median
    assert s.p25 == 600000 and s.p75 == 1000000
    assert s.confidence == "low"  # only 5 salaries
    assert "no-pay" not in s.posting_ids


def test_no_salaries_gives_none():
    assert stats.salary_stats([posting("1"), posting("2")], "INR") is None


# ---- skills ----

def test_skill_counts_once_per_posting_and_merges_spellings():
    found = [
        PostingSkills(posting_id="1", skills=["SQL", "MS Excel", "sql"]),
        PostingSkills(posting_id="2", skills=["SQL", "Excel"]),
        PostingSkills(posting_id="3", skills=["Python"]),
        PostingSkills(posting_id="4", skills=[]),
    ]
    result = stats.skill_stats(found, postings_analysed=4)

    assert result[0].skill == "SQL" and result[0].postings == 2 and result[0].share == 50.0
    excel = next(s for s in result if s.skill == "Excel")
    assert excel.posting_ids == ["1", "2"]  # evidence: exactly which postings


# ---- demand ----

def test_demand_counts_companies_and_recent_postings():
    today = datetime(2026, 12, 14, tzinfo=timezone.utc)
    postings = [
        posting("1", company="Acme", created="2026-12-12T00:00:00Z"),
        posting("2", company="Acme", created="2026-12-01T00:00:00Z"),
        posting("3", company="Globex", created="2026-12-13T00:00:00Z"),
        posting("4", company="Unknown", created="not a date"),
    ]
    d = stats.demand_stats(postings, market_total=634, today=today)

    assert d.market_total == 634
    assert d.companies_hiring == 2  # "Unknown" is not counted
    assert d.top_companies[0].company == "Acme" and d.top_companies[0].postings == 2
    assert d.posted_recently == 2 and d.recent_share == 50.0


# ---- parallel batches (Send API) ----

def test_after_fetch_sends_one_batch_per_10_postings():
    plan = SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in")
    postings = [posting(str(i)) for i in range(35)]

    sends = after_fetch({"search_plan": plan, "postings": postings, "fetch_attempts": 1})

    assert all(isinstance(s, Send) and s.node == "extract_skills" for s in sends)
    assert [len(s.arg["skill_batch"]) for s in sends] == [10, 10, 10, 5]


def test_after_fetch_with_no_postings_skips_skill_reading():
    plan = SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in")
    state = {"search_plan": plan, "postings": [], "fetch_attempts": 1 + config.MAX_BROADEN_RETRIES}
    assert after_fetch(state) == "compute_stats"


def test_extract_skills_drops_ids_not_in_batch(monkeypatch):
    reply = SkillBatch(postings=[
        PostingSkills(posting_id="1", skills=["SQL"]),
        PostingSkills(posting_id="made-up", skills=["Python"]),
    ])
    monkeypatch.setattr(analyse, "get_skill_extractor", lambda: FakeLLM(reply))

    out = analyse.extract_skills({"skill_batch": [posting("1")], "skill_role": "Data Analyst"})

    assert [p.posting_id for p in out["posting_skills"]] == ["1"]


def test_extract_skills_failure_is_a_note_not_a_crash():
    out = analyse.extract_skills({"skill_batch": [posting("1")], "skill_role": "Data Analyst"})
    assert "failed" in out["errors"][0]


# ---- whole graph ----

class SkillsForEveryPosting:
    """Fake skill LLM: says every posting in the batch asks for SQL."""

    def invoke(self, messages):
        text = messages[-1].content
        ids = [line.split("]")[0].replace("[id: ", "") for line in text.splitlines() if line.startswith("[id: ")]
        return SkillBatch(postings=[PostingSkills(posting_id=i, skills=["SQL"]) for i in ids])


def test_graph_runs_analysis_after_fetch(monkeypatch):
    clear = RequestAssessment(is_clear=True, interpreted_role="Data Analyst",
                              interpreted_location="Bangalore", country_code="in")
    monkeypatch.setattr(clarify, "get_assessor", lambda: FakeLLM(clear))
    monkeypatch.setattr(analyse, "get_skill_extractor", lambda: SkillsForEveryPosting())
    graph = build_graph()
    thread = {"configurable": {"thread_id": str(uuid.uuid4())}}

    out = graph.invoke({"request": HiringRequest(query="Data Analyst, Bangalore")}, thread)

    a = out["analysis"]
    assert a.demand.postings_analysed == len(out["postings"])
    assert a.salary is not None and a.salary.currency == "INR"
    # every batch ran and was merged: SQL found in all postings
    assert a.skills[0].skill == "SQL" and a.skills[0].share == 100.0
