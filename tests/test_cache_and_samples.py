"""Tests for the 24-hour cache, link cleaning and saving sample runs. No real API calls.

Run: .venv\\Scripts\\python -m pytest tests -q
"""

import json
import uuid
from datetime import datetime, timedelta, timezone

import cli
from app import config
from app.agent.graph import build_graph
from app.agent.nodes import clarify
from app.schemas.request import HiringRequest, RequestAssessment
from app.services import adzuna
from app.utils.postings import clean_url


class FakeResponse:
    status_code = 200

    def json(self):
        return {"count": 5, "results": []}


def use_fake_api(monkeypatch, tmp_path):
    """Fake keys, a temporary cache folder, and an httpx.get that counts calls."""
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "id")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "key")
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path))
    calls = []
    monkeypatch.setattr(adzuna.httpx, "get", lambda *a, **k: calls.append(1) or FakeResponse())
    return calls


def age_cache_file(params, hours):
    """Pretend the saved search was fetched `hours` ago."""
    path = adzuna.cache_file_for("in", params)
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["fetched_at"] = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    path.write_text(json.dumps(saved), encoding="utf-8")


# ---- cache ----

def test_same_search_within_24_hours_uses_the_cache(monkeypatch, tmp_path):
    calls = use_fake_api(monkeypatch, tmp_path)
    params = {"what": "Data Analyst"}

    adzuna.call_adzuna("in", params)
    second = adzuna.call_adzuna("in", params)

    assert len(calls) == 1  # second search cost no API call
    assert "_from_cache_fetched_at" in second  # and we know it came from the cache


def test_search_older_than_24_hours_calls_the_api_again(monkeypatch, tmp_path):
    calls = use_fake_api(monkeypatch, tmp_path)
    params = {"what": "Data Analyst"}

    adzuna.call_adzuna("in", params)
    age_cache_file(params, hours=25)
    fresh = adzuna.call_adzuna("in", params)

    assert len(calls) == 2
    assert "_from_cache_fetched_at" not in fresh


def test_ttl_zero_never_uses_the_cache(monkeypatch, tmp_path):
    calls = use_fake_api(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "CACHE_TTL_HOURS", 0)

    adzuna.call_adzuna("in", {"what": "Data Analyst"})
    adzuna.call_adzuna("in", {"what": "Data Analyst"})

    assert len(calls) == 2


def test_different_city_is_a_different_search(monkeypatch, tmp_path):
    calls = use_fake_api(monkeypatch, tmp_path)
    adzuna.call_adzuna("in", {"what": "Data Analyst", "where": "Bangalore"})
    adzuna.call_adzuna("in", {"what": "Data Analyst", "where": "Pune"})
    assert len(calls) == 2


def test_old_format_cache_file_is_ignored(monkeypatch, tmp_path):
    calls = use_fake_api(monkeypatch, tmp_path)
    params = {"what": "Data Analyst"}
    path = adzuna.cache_file_for("in", params)
    path.write_text(json.dumps({"count": 1, "results": []}), encoding="utf-8")  # no fetched_at

    adzuna.call_adzuna("in", params)

    assert len(calls) == 1


# ---- links ----

def test_app_id_is_removed_from_links():
    url = "https://www.adzuna.in/details/5955041425?utm_medium=api&utm_source=abc123&se=xyz"
    cleaned = clean_url(url)
    assert "abc123" not in cleaned and "utm_" not in cleaned
    assert cleaned == "https://www.adzuna.in/details/5955041425?se=xyz"
    assert clean_url(None) == ""


# ---- saving a sample ----

def test_save_sample_writes_markdown_and_json(monkeypatch, tmp_path):
    clear = RequestAssessment(is_clear=True, interpreted_role="Data Analyst",
                              interpreted_location="Bangalore", country_code="in")
    monkeypatch.setattr(clarify, "get_assessor", lambda: type("Fake", (), {"invoke": lambda self, m: clear})())
    request = HiringRequest(role="Data Analyst", location="Bangalore")
    final = build_graph().invoke({"request": request}, {"configurable": {"thread_id": str(uuid.uuid4())}})
    monkeypatch.chdir(tmp_path)

    cli.save_sample("test_run", request, final)

    md = (tmp_path / "samples" / "test_run.md").read_text(encoding="utf-8")
    assert "## Clarifying questions" in md and "did not pause" in md
    assert "# Data Analyst, Bangalore" in md
    data = json.loads((tmp_path / "samples" / "test_run.json").read_text(encoding="utf-8"))
    assert data["request"]["role"] == "Data Analyst" and data["brief"]["facts"]


# ---- search by title only ----

def test_tool_searches_job_titles_only(monkeypatch):
    from app.tools.search_jobs import search_jobs
    monkeypatch.setattr(config, "JOBS_SOURCE", "adzuna")
    sent = {}
    monkeypatch.setattr(adzuna, "call_adzuna", lambda country, params: sent.update(params) or {"results": []})

    search_jobs.invoke({"title": "Data Analyst", "location": "Bangalore", "country_code": "in"})

    assert sent["title_only"] == "Data Analyst"
    assert "what" not in sent  # "what" also matches descriptions, which brought in other jobs


def test_sample_mode_only_answers_for_bangalore():
    # otherwise a search for Pune would show Bangalore's postings as Pune's
    from app.tools.search_jobs import search_jobs
    pune = search_jobs.invoke({"type": "tool_call", "id": "1", "name": "search_jobs",
                               "args": {"title": "Data Analyst", "location": "Pune", "country_code": "in"}})
    bangalore = search_jobs.invoke({"type": "tool_call", "id": "2", "name": "search_jobs",
                                    "args": {"title": "Data Analyst", "location": "Bangalore, India",
                                             "country_code": "in"}})
    assert pune.artifact["postings"] == [] and pune.artifact["total_count"] == 0
    assert len(bangalore.artifact["postings"]) == 50
