"""Tests for planning the search and fetching postings. Uses the saved Adzuna sample, no API calls.

Run: .venv\\Scripts\\python -m pytest tests -q
"""

import json
import uuid

import httpx
import pytest
from langchain_core.messages import AIMessage

from app import config
from app.agent.graph import build_graph
from app.agent.nodes import clarify, search
from app.schemas.request import HiringRequest, RequestAssessment
from app.schemas.search import Posting, SearchPlan
from app.services import adzuna
from app.tools.search_jobs import search_jobs
from app.utils.postings import parse_posting, remove_duplicates


def load_sample_results():
    with open(config.SAMPLE_FILE, encoding="utf-8") as f:
        return json.load(f)["results"]


def make_posting(id, title="Data Analyst", company="IBM", description="Analyse data with SQL"):
    return Posting(id=id, title=title, company=company, location="Bangalore",
                   created="2026-12-01T00:00:00Z", description=description)


def make_plan(titles=("Data Analyst",), country="in"):
    return SearchPlan(title_variants=list(titles), location="Bangalore", country_code=country)


def clear_assessment(country="in"):
    return RequestAssessment(is_clear=True, interpreted_role="Data Analyst",
                             interpreted_location="Bangalore", country_code=country)


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def invoke(self, messages):
        return self.reply


# ---- turning raw Adzuna JSON into Posting objects ----

def test_parse_real_sample():
    postings = [parse_posting(r) for r in load_sample_results()]
    assert len(postings) == 50
    assert postings[0].company == "Rentomojo"
    assert postings[0].salary_min == 800000
    assert sum(1 for p in postings if p.salary_min) == 21  # only 21 of 50 show a salary


def test_parse_missing_fields_does_not_crash():
    p = parse_posting({})
    assert p.company == "Unknown"
    assert p.salary_min is None


def test_html_tags_removed():
    p = parse_posting({"title": "<strong>Data</strong> Analyst"})
    assert p.title == "Data Analyst"


# ---- removing duplicates ----

def test_same_id_is_removed():
    assert len(remove_duplicates([make_posting("1"), make_posting("1")])) == 1


def test_same_job_with_different_id_is_removed():
    assert len(remove_duplicates([make_posting("1"), make_posting("2")])) == 1


def test_same_company_different_job_is_kept():
    a = make_posting("1", description="Marketing analytics team")
    b = make_posting("2", description="Finance reporting team")
    assert len(remove_duplicates([a, b])) == 2


# ---- the search_jobs tool ----

def run_tool(**args):
    call = {"name": "search_jobs", "args": args, "id": "test-1", "type": "tool_call"}
    return search_jobs.invoke(call)


def test_tool_in_sample_mode_returns_postings():
    msg = run_tool(title="Data Analyst", location="Bangalore", country_code="in")
    assert len(msg.artifact["postings"]) == 50
    assert msg.artifact["total_count"] == 634
    assert "SAMPLE FILE" in msg.content


def test_tool_api_error_does_not_crash(monkeypatch):
    monkeypatch.setattr(config, "JOBS_SOURCE", "adzuna")

    def broken(country, params):
        raise adzuna.AdzunaError("HTTP 401: wrong key")

    monkeypatch.setattr(adzuna, "call_adzuna", broken)
    msg = run_tool(title="Data Analyst", location="Bangalore", country_code="in")
    assert msg.artifact["postings"] == []
    assert "401" in msg.artifact["error"]


def test_missing_keys_gives_clear_error(monkeypatch):
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "")
    with pytest.raises(adzuna.AdzunaError, match="missing"):
        adzuna.call_adzuna("in", {"what": "x"})


def test_timeout_is_retried_then_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "id")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "key")
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(adzuna.time, "sleep", lambda s: None)  # don't actually wait
    calls = []

    def slow(*args, **kwargs):
        calls.append(1)
        raise httpx.TimeoutException("too slow")

    monkeypatch.setattr(adzuna.httpx, "get", slow)
    with pytest.raises(adzuna.AdzunaError, match="attempts"):
        adzuna.call_adzuna("in", {"what": "x"})
    assert len(calls) == config.ADZUNA_MAX_ATTEMPTS


# ---- our checks on the search plan ----

def test_plan_check_cleans_titles_and_forces_country():
    plan = SearchPlan(
        title_variants=["Data Analyst", "data analyst", " ", "BI Analyst", "Analyst", "Extra"],
        location="Bangalore", country_code="us", max_days_old=500,
    )
    checked = search.check_plan(plan, clear_assessment(country="in"))
    assert checked.title_variants == ["Data Analyst", "BI Analyst", "Analyst"]
    assert checked.country_code == "in"  # planner can't change the country
    assert checked.max_days_old == config.DEFAULT_MAX_DAYS_OLD


# ---- fetch_postings node ----

class FakeLLMSequence:
    """Returns the given replies one by one (one per loop turn)."""

    def __init__(self, replies):
        self.replies = list(replies)

    def invoke(self, messages):
        return self.replies.pop(0)


def search_call(title, id):
    return {"name": "search_jobs", "args": {"title": title, "location": "Bangalore"}, "id": id}


def test_fetch_runs_the_searches_the_llm_chose(monkeypatch):
    replies = [
        AIMessage(content="", tool_calls=[search_call("Data Analyst", "a")]),
        AIMessage(content="", tool_calls=[search_call("BI Analyst", "b")]),
        AIMessage(content="DONE"),  # no tool call = the model is finished
    ]
    monkeypatch.setattr(search, "get_fetch_llm", lambda: FakeLLMSequence(replies))

    # synonyms turned on (as in retry 1), so both titles should be searched
    plan = make_plan(["Data Analyst", "BI Analyst"]).model_copy(update={"use_synonyms": True})
    out = search.fetch_postings({"search_plan": plan})

    searches = [line for line in out["fetch_log"] if "SAMPLE FILE" in line]
    assert len(searches) == 2  # the LLM asked for 2 searches, we ran 2
    # sample mode returns the same 50 postings twice, so duplicates must be removed
    unique_in_sample = len(remove_duplicates([parse_posting(r) for r in load_sample_results()]))
    assert len(out["postings"]) == unique_in_sample
    assert out["fetch_attempts"] == 1


def test_first_search_uses_only_the_main_title():
    plan = make_plan(["Machine Learning Engineer", "ML Engineer", "AI Engineer"])
    assert search.searches_to_run(plan) == [("Machine Learning Engineer", "Bangalore")]  # 1 API call


def test_synonyms_and_peer_cities_searches():
    plan = make_plan(["Machine Learning Engineer", "ML Engineer"])
    with_synonyms = plan.model_copy(update={"use_synonyms": True})
    assert len(search.searches_to_run(with_synonyms)) == 2
    in_peers = plan.model_copy(update={"extra_locations": ["Pune", "Hyderabad"]})
    assert search.searches_to_run(in_peers) == [
        ("Machine Learning Engineer", "Pune"), ("Machine Learning Engineer", "Hyderabad")]


def test_fetch_falls_back_when_llm_fails():
    # conftest makes the LLM fail, so we should search the planned titles directly
    out = search.fetch_postings({"search_plan": make_plan(["Data Analyst"])})
    assert len(out["postings"]) > 0
    assert any("searched each planned title directly" in e for e in out["errors"])


def test_fetch_without_country_does_not_search():
    out = search.fetch_postings({"search_plan": make_plan(country=None)})
    assert out["postings"] == []
    assert any("no supported country" in e for e in out["errors"])


# ---- whole graph ----

def test_graph_goes_from_request_to_postings(monkeypatch):
    monkeypatch.setattr(clarify, "get_assessor", lambda: FakeLLM(clear_assessment()))
    graph = build_graph()
    thread = {"configurable": {"thread_id": str(uuid.uuid4())}}

    out = graph.invoke({"request": HiringRequest(role="Data Analyst", location="Bangalore")}, thread)

    assert out["search_plan"].title_variants == ["Data Analyst"]  # fallback plan (LLM blocked)
    assert len(out["postings"]) > 0
    assert out["market_total"] == 634
