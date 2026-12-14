"""Brief step: the LLM writes the market brief from numbered facts, then Python checks it.

Checks on the LLM's draft:
- a finding that cites no real fact is dropped
- a finding with a number that isn't in its facts is dropped (no made-up or rounded numbers)
- confidence and the number of postings are copied from the cited facts, the LLM can't choose them
- the recommendations (job title, salary band, lead skills) are calculated by Python
If the LLM fails, Python writes a plain brief straight from the facts.
"""

import re
from collections import Counter

from langchain_core.messages import HumanMessage, SystemMessage

from app import config
from app.agent.state import ScoutState
from app.prompts import brief as prompts
from app.schemas.brief import BriefDraft, Insight, MarketBrief, PostingLink, Recommendations
from app.services.llm import get_structured_llm
from app.utils.facts import build_facts, money

CONFIDENCE_ORDER = ["low", "medium", "high"]


def get_writer():
    return get_structured_llm(BriefDraft)


# ---------------- checks ----------------

# "9.25 lakh" and "925k" are the same number as "925,000", just written differently
UNITS = {"k": 1_000, "lakh": 100_000, "lakhs": 100_000, "l": 100_000, "million": 1_000_000, "m": 1_000_000}


def numbers_in(text):
    """'INR 925,000, 9.25 lakh and 33.3%' -> {'925000', '33.3'}

    Units are converted, so the same amount written another way still matches.
    Rounding is NOT allowed: '13.4 lakh' does not match 1,337,500.
    """
    found = set()
    for number, unit in re.findall(r"(\d[\d,]*(?:\.\d+)?)\s*(k|lakhs?|L|million|M)?\b", text, flags=re.IGNORECASE):
        value = float(number.replace(",", "")) * UNITS.get(unit.lower(), 1)
        value = round(value, 2)
        found.add(str(int(value)) if value == int(value) else str(value))
    return found


def unknown_numbers(text, facts):
    """Numbers in the text that don't appear in any of the facts."""
    # our own must-have threshold is a rule, not a data number, so the brief may mention it
    allowed = {str(config.MUST_HAVE_SKILL_SHARE)}
    for f in facts:
        allowed |= numbers_in(f.text)
    # small numbers like "top 3 skills" are fine without a source
    return sorted(n for n in numbers_in(text) if n not in allowed and float(n) > 10)


def has_only_known_numbers(text, facts):
    return not unknown_numbers(text, facts)


def make_insight(text, cited):
    """Python sets confidence and posting count from the facts: the weakest fact decides."""
    lowest = min((f.confidence for f in cited), key=CONFIDENCE_ORDER.index)
    smallest = min(cited, key=lambda f: f.based_on)
    return Insight(text=text.strip(), fact_ids=[f.id for f in cited], confidence=lowest,
                   based_on=smallest.based_on, based_on_kind=smallest.based_on_kind)


def check_insights(drafts, facts_by_id, corrections):
    checked = []
    for d in drafts:
        cited = [facts_by_id[i] for i in d.fact_ids if i in facts_by_id]
        if not cited:
            corrections.append(f"Dropped a finding that cited no real evidence: \"{d.text[:60]}...\"")
            continue
        bad = unknown_numbers(d.text, cited)
        if bad:
            corrections.append(f"Dropped a finding with numbers not found in its evidence ({', '.join(bad)}): "
                               f"\"{d.text[:60]}...\"")
            continue
        checked.append(make_insight(d.text, cited))
    return checked


# ---------------- recommendations and outlook (Python) ----------------

def most_common_title(postings, role):
    """The job title to suggest: one most employers use, or else the role we searched.

    A posting title is only suggested if at least TITLE_SHARE % of the postings use it, from at least
    2 companies. Titles like "Principal Platform Software Engineer" from one company don't represent the market.
    """
    titles = Counter(p.title.strip() for p in postings if p.title)
    if not titles:
        return role
    title, count = titles.most_common(1)[0]
    companies = {p.company.strip().lower() for p in postings if p.title.strip() == title}
    if count * 100 >= config.TITLE_SHARE * len(postings) and len(companies) >= 2:
        return title
    return role


def build_recommendations(analysis, postings, role):
    if analysis is None or analysis.demand.postings_analysed == 0:
        return None
    s = analysis.salary
    band = None
    if s:
        band = f"{money(s.p25, s.currency)} to {money(s.p75, s.currency)} a year"
    return Recommendations(
        job_title=most_common_title(postings, role),
        salary_band=band,
        lead_skills=[k.skill for k in analysis.skills[:3]],
    )


OUTLOOK_MEANING = {
    "Hard to fill": "very high demand: expect a long time to hire or premium pay",
    "Competitive": "many employers are hiring the same profile, so pay and a good job ad matter",
    "Favourable": "few employers are hiring, so standard pay should be competitive",
}


def rule_outlook(analysis):
    """The hiring outlook from fixed thresholds, so the same data always gets the same label.

    Returns (label, plain reason). The reason is used when the LLM's own reason can't be checked.
    """
    d = analysis.demand
    if d.market_total >= config.HARD_TO_FILL_MIN_JOBS and d.recent_share >= config.HARD_TO_FILL_MIN_RECENT:
        return "Hard to fill", (f"At least {d.market_total} jobs are open and {d.recent_share}% of the postings "
                                f"are from the last 7 days.")
    if d.companies_hiring >= config.COMPETITIVE_MIN_COMPANIES or d.recent_share >= config.COMPETITIVE_MIN_RECENT:
        return "Competitive", (f"{d.companies_hiring} different companies are hiring and {d.recent_share}% "
                               f"of the postings are from the last 7 days.")
    return "Favourable", f"Only {d.companies_hiring} companies are hiring in the postings analysed."


# ---------------- fallback: no LLM ----------------

def plain_summary(facts, role, location):
    if not facts:
        return f"No matching job postings were found for {role} in {location}, so there is no market data to report."
    first = {topic: next((f.text for f in facts if f.topic == topic), "") for topic in ("demand", "pay", "skills")}
    return " ".join(text for text in first.values() if text)


def plain_findings(facts):
    """A few key facts, as they are: 3 on demand, 2 on pay, 2 on skills."""
    picked = []
    for topic, how_many in (("demand", 3), ("pay", 2), ("skills", 2)):
        picked += [f for f in facts if f.topic == topic][:how_many]
    return [make_insight(f.text, [f]) for f in picked]


# ---------------- run notes (written by Python) ----------------

def places_searched(plan):
    """'Pune', or 'Pune, Bengaluru and Mumbai' after widening to peer cities."""
    places = [plan.location or "the whole country"] + plan.extra_locations
    return places[0] if len(places) == 1 else ", ".join(places[:-1]) + " and " + places[-1]


def data_note(state, plan):
    analysis = state.get("analysis")
    n = analysis.demand.postings_analysed if analysis else 0
    where = places_searched(plan)
    if n == 0:
        return f"No relevant job postings were found in {where} from the last {plan.max_days_old} days."
    salaries = analysis.salary.postings_with_salary + len(analysis.salary.left_out) if analysis.salary else 0
    shown = f"{salaries} of them show a salary" if salaries else "none of them show a salary"
    return f"Based on {n} job postings in {where} from the last {plan.max_days_old} days; {shown}."


def build_run_notes(state):
    plan = state["search_plan"]
    notes = []
    if config.JOBS_SOURCE == "sample":
        notes.append("This run used saved sample data (Data Analyst postings in Bangalore only), not live postings.")
    notes.append(data_note(state, plan))
    if plan.use_synonyms and len(plan.title_variants) > 1:
        notes.append(f"Job titles searched: {', '.join(plan.title_variants)}.")

    clarifications = state.get("clarifications", [])
    if clarifications:
        for qa in clarifications:
            notes.append(f"Asked: {qa.question} Answer: {qa.answer}")
    else:
        notes.append("No questions were asked: the request was clear.")

    if any("saved copy fetched at" in line for line in state.get("fetch_log", [])):
        notes.append(f"Some postings come from a saved search less than {config.CACHE_TTL_HOURS:g} hours old.")
    notes += state.get("assumptions", [])
    if state.get("analysis"):
        notes += state["analysis"].notes
    return notes


# ---------------- node ----------------

def write_brief(state: ScoutState):
    a = state["assessment"]
    plan = state["search_plan"]
    role = plan.title_variants[0] if plan else a.interpreted_role
    location = a.interpreted_location or (plan.location if plan else "")
    analysis = state.get("analysis")
    postings = state.get("postings", [])
    facts = build_facts(analysis, role, places_searched(plan) if plan else "") if analysis else []
    facts_by_id = {f.id: f for f in facts}

    problems = list(state.get("errors", []))
    base = {
        "role": role,
        "location": location,
        "currency": config.ADZUNA_COUNTRIES.get(plan.country_code or "", ""),
        "recommendations": build_recommendations(analysis, postings, role),
        "run_notes": build_run_notes(state),
        "facts": facts,
        "example_postings": [PostingLink(title=p.title, company=p.company, url=p.url) for p in postings[:5]],
    }

    if not facts:
        # nothing to analyse, so nothing for the LLM to write
        return {"brief": MarketBrief(**base, summary=plain_summary(facts, role, location),
                                     outlook_reason="Not enough data to judge.", problems=problems)}

    outlook, rule_reason = rule_outlook(analysis)
    fact_lines = "\n".join(f"{f.id} [{f.topic}, confidence {f.confidence}]: {f.text}" for f in facts)
    messages = [
        SystemMessage(prompts.BRIEF_SYSTEM.format(must_have=config.MUST_HAVE_SKILL_SHARE)),
        HumanMessage(prompts.BRIEF_USER.format(role=role, location=location, facts=fact_lines,
                                               outlook=outlook, outlook_meaning=OUTLOOK_MEANING[outlook])),
    ]
    try:
        draft = get_writer().invoke(messages)
    except Exception as e:
        problems.append(f"write_brief: LLM failed ({type(e).__name__}), so the brief lists the key facts directly.")
        brief = MarketBrief(**base, summary=plain_summary(facts, role, location), outlook=outlook,
                            outlook_reason=rule_reason, findings=plain_findings(facts), problems=problems,
                            written_by="fallback")
        return {"brief": brief}

    corrections = []
    summary = draft.summary.strip()
    bad = unknown_numbers(summary, facts)
    if bad:
        corrections.append(f"The written summary had numbers not found in the evidence ({', '.join(bad)}), "
                           "so a plain summary is used.")
        summary = plain_summary(facts, role, location)

    # the label comes from the rule; the LLM's reason must be backed by real facts, or we use the rule's reason
    reason = draft.outlook_reason.strip()
    cited = [facts_by_id[i] for i in draft.outlook_fact_ids if i in facts_by_id]
    if not cited or not reason or unknown_numbers(reason, cited):
        corrections.append("The written outlook reason wasn't backed by the evidence, so the rule's reason is used.")
        reason = rule_reason

    findings = check_insights(draft.findings, facts_by_id, corrections)
    if not findings:
        findings = plain_findings(facts)

    brief = MarketBrief(**base, summary=summary, outlook=outlook, outlook_reason=reason,
                        findings=findings, problems=problems, corrections=corrections)
    return {"brief": brief}
