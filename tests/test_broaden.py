"""Tests for the "enough postings?" decision and widening the search. No API calls.

Run: .venv\\Scripts\\python -m pytest tests -q
"""

import uuid

from app import config
from app.agent.graph import build_graph
from app.agent.nodes import clarify, search
from app.agent.routing import route_after_fetch
from app.schemas.request import HiringRequest, RequestAssessment
from app.schemas.search import PeerCities, Posting, SearchPlan
from app.utils import city_tiers
from app.utils.postings import is_relevant


def make_plan(location="Bangalore", country="in", titles=("Data Analyst",)):
    return SearchPlan(title_variants=list(titles), location=location, country_code=country)


def postings(n):
    return [Posting(id=str(i), title="Data Analyst", company=f"C{i}", location="Bangalore",
                    created="2026-12-01T00:00:00Z") for i in range(n)]


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def invoke(self, messages):
        return self.reply


# ---- which postings count as the same job ----

def test_relevant_titles():
    assert is_relevant("Senior Data Analyst - Reporting", ["Data Analyst"])
    assert is_relevant("Data Analysts", ["Data Analyst"])  # plural
    assert not is_relevant("Sales Executive", ["Data Analyst"])
    assert not is_relevant("Business Analyst", ["Data Analyst"])


def test_specialisation_is_kept():
    # an ML search must not pick up frontend jobs, even though both are "engineers"
    ml_titles = ["Machine Learning Engineer", "ML Engineer"]
    assert is_relevant("Senior ML Engineer", ml_titles)
    assert not is_relevant("Frontend Engineer", ml_titles)
    assert not is_relevant("Software Engineer", ml_titles)


# ---- city tiers ----

def test_tier_1_peers_for_bangalore():
    assert city_tiers.peer_cities("Bangalore, Karnataka") == ["Hyderabad", "Pune", "Mumbai"]
    assert city_tiers.tier_name("Bengaluru") == "tier 1"


def test_tier_2_city_gets_tier_2_peers():
    peers = city_tiers.peer_cities("Nagpur")
    assert city_tiers.tier_name("Nagpur") == "tier 2"
    assert "Nagpur" not in peers
    assert all(p in city_tiers.TIER_2 for p in peers)  # never jumps to Bangalore


def test_unknown_city_has_no_listed_peers():
    assert city_tiers.peer_cities("Smalltown") == []


# ---- the router ----

def test_enough_postings_continues():
    state = {"search_plan": make_plan(), "postings": postings(config.MIN_RELEVANT_POSTINGS), "fetch_attempts": 1}
    assert route_after_fetch(state) == "enough"


def test_too_few_postings_broadens():
    state = {"search_plan": make_plan(), "postings": postings(5), "fetch_attempts": 1}
    assert route_after_fetch(state) == "broaden_search"


def test_stops_after_two_retries():
    state = {"search_plan": make_plan(), "postings": postings(5), "fetch_attempts": 1 + config.MAX_BROADEN_RETRIES}
    assert route_after_fetch(state) == "enough"


def test_no_country_does_not_broaden():
    state = {"search_plan": make_plan(country=None), "postings": [], "fetch_attempts": 1}
    assert route_after_fetch(state) == "enough"


# ---- broaden_search node ----

def test_retry_1_looks_further_back_in_time():
    out = search.broaden_search({"search_plan": make_plan(), "postings": postings(5), "fetch_attempts": 1})
    plan = out["search_plan"]
    assert plan.max_days_old == config.BROADENED_MAX_DAYS_OLD
    assert plan.use_synonyms  # now also search the other names of the job
    assert plan.location == "Bangalore"  # same city
    assert plan.extra_locations == []


def test_retry_2_india_uses_same_tier_cities():
    out = search.broaden_search({"search_plan": make_plan(), "postings": postings(5), "fetch_attempts": 2})
    plan = out["search_plan"]
    assert plan.extra_locations == ["Hyderabad", "Pune", "Mumbai"]
    assert plan.country_code == "in"  # never another country
    assert "tier 1" in out["assumptions"][0]


def test_retry_2_other_country_asks_llm(monkeypatch):
    reply = PeerCities(cities=["Dallas", "Austin", "Denver", "Houston"])
    monkeypatch.setattr(search, "get_peer_llm", lambda: FakeLLM(reply))
    plan = make_plan(location="Austin, Texas", country="us")

    out = search.broaden_search({"search_plan": plan, "postings": postings(5), "fetch_attempts": 2})

    # the original city is removed and we keep at most 3
    assert out["search_plan"].extra_locations == ["Dallas", "Denver", "Houston"]


def test_retry_2_whole_country_cannot_widen():
    out = search.broaden_search({"search_plan": make_plan(location=""), "postings": postings(5), "fetch_attempts": 2})
    assert out["search_plan"].extra_locations == []
    assert "could not widen" in out["assumptions"][0]


# ---- whole graph ----

def test_graph_broadens_twice_then_continues(monkeypatch):
    # sample file has 48 Data Analyst postings; ask for more so it has to widen
    monkeypatch.setattr(config, "MIN_RELEVANT_POSTINGS", 100)
    clear = RequestAssessment(is_clear=True, interpreted_role="Data Analyst",
                              interpreted_location="Bangalore", country_code="in")
    monkeypatch.setattr(clarify, "get_assessor", lambda: FakeLLM(clear))
    graph = build_graph()
    thread = {"configurable": {"thread_id": str(uuid.uuid4())}}

    out = graph.invoke({"request": HiringRequest(query="Data Analyst, Bangalore")}, thread)

    assert out["fetch_attempts"] == 3  # first search + 2 retries
    assert out["search_plan"].max_days_old == config.BROADENED_MAX_DAYS_OLD
    assert out["search_plan"].extra_locations == ["Hyderabad", "Pune", "Mumbai"]
    assert any("Hyderabad" in line for line in out["fetch_log"])  # peer cities were searched
    assert any("even after widening the search" in a for a in out["assumptions"])  # said so
