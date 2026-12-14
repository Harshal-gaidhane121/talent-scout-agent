"""Tests for the brief step: facts, the checks on the LLM's draft, the fallback and the Markdown.

Run: .venv\\Scripts\\python -m pytest tests -q
"""

import uuid

from app.agent.graph import build_graph
from app.agent.nodes import brief, clarify
from app.schemas.analysis import CompanyCount, DemandStats, MarketAnalysis, SalaryStats, SkillStat
from app.schemas.brief import BriefDraft, DraftInsight
from app.schemas.request import HiringRequest, RequestAssessment
from app.schemas.search import SearchPlan
from app.utils.facts import build_facts
from app.utils.render import to_markdown


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def invoke(self, messages):
        return self.reply


def make_analysis():
    return MarketAnalysis(
        salary=SalaryStats(currency="INR", postings_with_salary=12, median=925000, p25=675000, p75=1337500,
                           lowest=100000, highest=2000000, confidence="medium", posting_ids=["1", "2"]),
        skills=[SkillStat(skill="SQL", postings=16, share=33.3, confidence="high", posting_ids=["1"])],
        demand=DemandStats(market_total=634, postings_analysed=48, companies_hiring=44,
                           top_companies=[CompanyCount(company="Acme", postings=3)],
                           posted_recently=10, recent_share=20.8, confidence="high"),
    )


def make_state():
    return {
        "assessment": RequestAssessment(is_clear=True, interpreted_role="Data Analyst",
                                        interpreted_location="Bangalore", country_code="in"),
        "search_plan": SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in"),
        "analysis": make_analysis(),
        "postings": [],
        "fetch_attempts": 1,
    }


def facts_by_id():
    return {f.id: f for f in build_facts(make_analysis(), "Data Analyst")}


# ---- facts ----

def test_facts_are_numbered_and_keep_evidence():
    facts = build_facts(make_analysis(), "Data Analyst")
    assert [f.id for f in facts] == [f"F{i}" for i in range(1, len(facts) + 1)]
    pay = [f for f in facts if f.topic == "pay"]
    assert "INR 925,000" in pay[0].text and pay[0].posting_ids == ["1", "2"]
    assert pay[0].confidence == "medium"


# ---- number check ----

def test_same_number_in_other_units_is_accepted():
    assert brief.numbers_in("INR 9.25 lakh") == brief.numbers_in("INR 925,000") == {"925000"}
    assert brief.numbers_in("925k") == {"925000"}


def test_rounded_numbers_are_caught():
    facts = list(facts_by_id().values())
    assert brief.unknown_numbers("over 600 open jobs", facts) == ["600"]  # fact says 634
    assert brief.unknown_numbers("pay up to 13.4 lakh", facts) == ["1340000"]  # fact says 1,337,500
    assert brief.unknown_numbers("SQL in 33.3% of the top 3 skills", facts) == []  # small numbers are fine


# ---- checks on the draft ----

def test_insight_without_real_evidence_is_dropped():
    notes = []
    kept = brief.check_insights([DraftInsight(text="Demand is rising.", fact_ids=["F99"])], facts_by_id(), notes)
    assert kept == [] and "no real evidence" in notes[0]


def test_insight_with_made_up_number_is_dropped():
    notes = []
    draft = [DraftInsight(text="Median pay is INR 1,000,000.", fact_ids=["F5"])]
    assert brief.check_insights(draft, facts_by_id(), notes) == []
    assert "1000000" in notes[0]


def test_confidence_is_the_lowest_of_the_cited_facts():
    facts = facts_by_id()
    demand_id = next(f.id for f in facts.values() if f.topic == "demand")  # high
    pay_id = next(f.id for f in facts.values() if f.topic == "pay")  # medium
    draft = [DraftInsight(text="Many companies hire and pay is solid.", fact_ids=[demand_id, pay_id])]

    kept = brief.check_insights(draft, facts, [])

    assert kept[0].confidence == "medium"


# ---- the node ----

def test_llm_brief_is_checked(monkeypatch):
    facts = facts_by_id()
    pay_id = next(f.id for f in facts.values() if f.topic == "pay")
    draft = BriefDraft(
        summary="Pay sits around INR 9.25 lakh.",
        demand=[DraftInsight(text="Lots of demand.", fact_ids=["F1"])],
        pay=[DraftInsight(text="Median is INR 925,000.", fact_ids=[pay_id]),
             DraftInsight(text="Pay is about 1 million.", fact_ids=[pay_id])],  # made-up number
        skills=[], outlook=[],
    )
    monkeypatch.setattr(brief, "get_writer", lambda: FakeLLM(draft))

    out = brief.write_brief(make_state())["brief"]

    assert out.written_by == "llm"
    assert out.summary == "Pay sits around INR 9.25 lakh."  # same number, other unit: kept
    assert [i.text for i in out.pay] == ["Median is INR 925,000."]
    assert any("Dropped" in n for n in out.run_notes)


def test_llm_failure_gives_plain_brief_from_facts():
    # conftest makes the writer fail
    out = brief.write_brief(make_state())["brief"]
    assert out.written_by == "fallback"
    assert out.pay and out.demand and out.skills  # every fact still reaches the user
    assert any("brief writer failed" in n for n in out.run_notes)


def test_no_postings_gives_a_clear_message():
    state = make_state()
    state["analysis"] = None
    out = brief.write_brief(state)["brief"]
    assert "No matching postings" in out.summary


# ---- markdown ----

def test_markdown_has_every_section_and_tags():
    md = to_markdown(brief.write_brief(make_state())["brief"])
    for heading in ["# Talent market brief", "## Pay", "## Top skills", "## Hiring outlook", "## Evidence", "## Run notes"]:
        assert heading in md
    assert "confidence; evidence: F" in md


# ---- whole graph ----

def test_graph_ends_with_a_brief(monkeypatch):
    clear = RequestAssessment(is_clear=True, interpreted_role="Data Analyst",
                              interpreted_location="Bangalore", country_code="in")
    monkeypatch.setattr(clarify, "get_assessor", lambda: FakeLLM(clear))
    graph = build_graph()
    thread = {"configurable": {"thread_id": str(uuid.uuid4())}}

    out = graph.invoke({"request": HiringRequest(query="Data Analyst, Bangalore")}, thread)

    assert out["brief"].role == "Data Analyst"
    assert out["brief"].facts  # numbers reached the brief


def test_no_relevant_postings_makes_no_demand_claims():
    # Adzuna's count can be high even when none of the postings are really this job
    state = make_state()
    empty = make_analysis().model_copy(update={
        "salary": None, "skills": [],
        "demand": make_analysis().demand.model_copy(update={"postings_analysed": 0, "companies_hiring": 0}),
    })
    state["analysis"] = empty

    out = brief.write_brief(state)["brief"]

    assert out.facts == []
    assert "No matching postings" in out.summary


def test_brief_prompt_has_the_must_have_rule():
    from app import config
    from app.prompts.brief import BRIEF_SYSTEM
    text = BRIEF_SYSTEM.format(must_have=config.MUST_HAVE_SKILL_SHARE)
    assert f"at least {config.MUST_HAVE_SKILL_SHARE}% of postings" in text


def test_brief_may_mention_the_must_have_threshold():
    facts = list(facts_by_id().values())
    assert brief.unknown_numbers("No skill reaches the 20% threshold.", facts) == []
