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


def median_fact_id():
    return next(f.id for f in facts_by_id().values() if f.text.startswith("Median"))


# ---- facts ----

def test_facts_are_numbered_and_keep_evidence():
    facts = build_facts(make_analysis(), "Data Analyst")
    assert [f.id for f in facts] == [f"F{i}" for i in range(1, len(facts) + 1)]
    median = next(f for f in facts if f.text.startswith("Median"))
    assert "INR 925,000" in median.text and median.posting_ids == ["1", "2"]
    assert median.confidence == "medium"
    assert median.based_on == 12 and median.based_on_kind == "salaries"


def test_facts_say_how_many_postings_show_pay():
    texts = [f.text for f in build_facts(make_analysis(), "Data Analyst")]
    assert "12 of the 48 postings (25.0%) show a salary." in texts


def test_facts_do_not_name_the_data_source():
    assert not any("Adzuna" in f.text for f in build_facts(make_analysis(), "Data Analyst"))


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
    draft = [DraftInsight(text="Many companies hire and pay is solid.", fact_ids=[demand_id, median_fact_id()])]

    kept = brief.check_insights(draft, facts, [])

    assert kept[0].confidence == "medium"  # the median fact is medium
    assert kept[0].based_on == 12 and kept[0].based_on_kind == "salaries"  # the smaller evidence


# ---- the node ----

def make_draft(**changes):
    values = dict(
        summary="Pay sits around INR 9.25 lakh.",
        findings=[DraftInsight(text="Median is INR 925,000.", fact_ids=[median_fact_id()]),
                  DraftInsight(text="Pay is about 1 million.", fact_ids=[median_fact_id()])],  # made-up number
        outlook_reason="44 different companies are hiring.",
        outlook_fact_ids=["F2"],
    )
    values.update(changes)
    return BriefDraft(**values)


def test_llm_brief_is_checked(monkeypatch):
    monkeypatch.setattr(brief, "get_writer", lambda: FakeLLM(make_draft()))

    out = brief.write_brief(make_state())["brief"]

    assert out.written_by == "llm"
    assert out.summary == "Pay sits around INR 9.25 lakh."  # same number, other unit: kept
    assert [i.text for i in out.findings] == ["Median is INR 925,000."]
    assert out.outlook == "Competitive" and out.outlook_reason == "44 different companies are hiring."
    assert any("Dropped" in c for c in out.corrections)
    assert "had problems" not in to_markdown(out)  # a correction is not a failure


def test_outlook_reason_with_made_up_number_uses_the_rule_reason(monkeypatch):
    draft = make_draft(outlook_reason="Only 5 people apply per job, 90 days to hire.")
    monkeypatch.setattr(brief, "get_writer", lambda: FakeLLM(draft))

    out = brief.write_brief(make_state())["brief"]

    assert out.outlook == "Competitive"  # 44 companies hiring
    assert "44 different companies" in out.outlook_reason


def demand(total, companies, recent_share):
    a = make_analysis()
    return a.model_copy(update={"demand": a.demand.model_copy(update={
        "market_total": total, "companies_hiring": companies, "recent_share": recent_share})})


def test_outlook_rule_thresholds():
    assert brief.rule_outlook(demand(408, 24, 100.0))[0] == "Hard to fill"  # many jobs, mostly new
    assert brief.rule_outlook(demand(634, 44, 2.1))[0] == "Competitive"  # many companies, few new
    assert brief.rule_outlook(demand(20, 4, 30.0))[0] == "Competitive"  # few companies, many new
    assert brief.rule_outlook(demand(12, 3, 10.0))[0] == "Favourable"


def test_same_data_always_gets_the_same_outlook(monkeypatch):
    # the LLM can't pick the label any more, so two runs on the same data agree
    monkeypatch.setattr(brief, "get_writer", lambda: FakeLLM(make_draft()))
    labels = {brief.write_brief(make_state())["brief"].outlook for _ in range(3)}
    assert labels == {"Competitive"}


def test_recommendations_are_calculated_by_python():
    out = brief.write_brief(make_state())["brief"]
    r = out.recommendations
    assert r.salary_band == "INR 675,000 to INR 1,337,500 a year"
    assert r.lead_skills == ["SQL"]
    assert r.job_title == "Data Analyst"  # no postings in this state, so the role


def test_job_title_is_the_most_common_posting_title():
    from app.schemas.search import Posting
    def make(rows):
        return [Posting(id=str(i), title=t, company=c, location="Bangalore", created="2026-12-01T00:00:00Z", url="")
                for i, (t, c) in enumerate(rows)]

    two_companies = make([("Data Analyst II", "Acme"), ("Data Analyst II", "Beta"), ("BI Analyst", "Acme")])
    assert brief.most_common_title(two_companies, "Data Analyst") == "Data Analyst II"

    # one company posting the same title many times doesn't make it the market's title
    one_company = make([("Principal Engineer", "Oracle")] * 5 + [("Software Engineer", "Dell")])
    assert brief.most_common_title(one_company, "Software Engineer") == "Software Engineer"

    # scattered titles: the most common is used in only 2 of 12 postings, under 20%
    scattered = make([("Senior SE, Core", "Oracle"), ("Senior SE, Core", "Dell")] +
                     [(f"Engineer {i}", f"Co {i}") for i in range(10)])
    assert brief.most_common_title(scattered, "Software Engineer") == "Software Engineer"


def test_llm_failure_gives_plain_brief_from_facts():
    # conftest makes the writer fail
    out = brief.write_brief(make_state())["brief"]
    assert out.written_by == "fallback"
    assert out.findings and out.outlook == "Competitive" and out.recommendations
    assert any("LLM failed" in p for p in out.problems)


def test_no_postings_gives_a_clear_message():
    state = make_state()
    state["analysis"] = None
    out = brief.write_brief(state)["brief"]
    assert "No matching job postings" in out.summary
    assert out.outlook is None and out.recommendations is None


def test_run_notes_have_data_size_and_questions():
    from app.schemas.request import ClarificationQA
    state = make_state()
    state["clarifications"] = [ClarificationQA(question="Which city?", answer="Bangalore", round=1)]
    notes = brief.write_brief(state)["brief"].run_notes
    assert any("Based on 48 job postings in Bangalore from the last 30 days; 12 of them show a salary." in n
               for n in notes)
    assert "Asked: Which city? Answer: Bangalore" in notes


# ---- markdown ----

def test_markdown_is_short_and_has_no_evidence_ids():
    md = to_markdown(brief.write_brief(make_state())["brief"])
    for heading in ["# Data Analyst, Bangalore", "Hiring outlook: Competitive", "## Recommendations",
                    "## Key findings", "## About this data"]:
        assert heading in md
    assert "confidence, 12 salaries)" in md or "confidence, 48 postings)" in md
    assert "F1" not in md and "Evidence" not in md and "Adzuna" not in md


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
    assert "No matching job postings" in out.summary


def test_brief_prompt_has_the_must_have_rule():
    from app import config
    from app.prompts.brief import BRIEF_SYSTEM
    text = BRIEF_SYSTEM.format(must_have=config.MUST_HAVE_SKILL_SHARE)
    assert f"at least {config.MUST_HAVE_SKILL_SHARE}% of postings" in text


def test_brief_may_mention_the_must_have_threshold():
    facts = list(facts_by_id().values())
    assert brief.unknown_numbers("No skill reaches the 20% threshold.", facts) == []


def test_job_count_names_the_places_searched():
    state = make_state()
    state["search_plan"] = state["search_plan"].model_copy(update={"extra_locations": ["Pune", "Mumbai"]})
    facts = brief.write_brief(state)["brief"].facts
    assert "At least 634 open jobs in Bangalore, Pune and Mumbai have 'Data Analyst' in the title." in facts[0].text
