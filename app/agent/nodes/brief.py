"""Brief step: the LLM writes the market brief from numbered facts, then Python checks it.

Checks on the LLM's draft:
- an insight that cites no real fact is dropped
- an insight with a number that isn't in its facts is dropped (no made-up or rounded numbers)
- confidence is copied from the cited facts, the LLM can't choose it
If the LLM fails, Python writes a plain brief straight from the facts.
"""

import re

from langchain_core.messages import HumanMessage, SystemMessage

from app import config
from app.agent.state import ScoutState
from app.prompts import brief as prompts
from app.schemas.brief import BriefDraft, Insight, MarketBrief, PostingLink
from app.services.llm import get_structured_llm
from app.utils.facts import build_facts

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


def check_insights(drafts, facts_by_id, notes):
    checked = []
    for d in drafts:
        cited = [facts_by_id[i] for i in d.fact_ids if i in facts_by_id]
        if not cited:
            notes.append(f"Dropped an insight that cited no real evidence: \"{d.text[:60]}...\"")
            continue
        bad = unknown_numbers(d.text, cited)
        if bad:
            notes.append(f"Dropped an insight with numbers not found in its evidence ({', '.join(bad)}): "
                         f"\"{d.text[:60]}...\"")
            continue
        lowest = min((f.confidence for f in cited), key=CONFIDENCE_ORDER.index)
        checked.append(Insight(text=d.text.strip(), fact_ids=[f.id for f in cited], confidence=lowest))
    return checked


# ---------------- fallback: no LLM ----------------

def plain_summary(facts, role, location):
    if not facts:
        return f"No matching postings were found for {role} in {location}, so there is no market data to report."
    first = {topic: next((f.text for f in facts if f.topic == topic), "") for topic in ("demand", "pay", "skills")}
    return " ".join(text for text in first.values() if text)


def facts_as_insights(facts, topic):
    return [Insight(text=f.text, fact_ids=[f.id], confidence=f.confidence) for f in facts if f.topic == topic]


# ---------------- run notes (written by Python) ----------------

def build_run_notes(state):
    plan = state["search_plan"]
    places = ", ".join([plan.location or "whole country"] + plan.extra_locations)
    titles = plan.title_variants if plan.use_synonyms else plan.title_variants[:1]
    notes = [
        f"Searched Adzuna ({plan.country_code}) for {', '.join(titles)} in {places}, "
        f"postings from the last {plan.max_days_old} days, {state.get('fetch_attempts', 0)} fetch round(s).",
        "Every number is calculated in Python from the postings; the LLM only wrote the wording.",
    ]
    if any("saved copy fetched at" in line for line in state.get("fetch_log", [])):
        notes.append(f"Some searches were answered from a saved copy less than "
                     f"{config.CACHE_TTL_HOURS:g} hours old instead of a new API call.")
    notes += state.get("assumptions", [])
    if state.get("analysis"):
        notes += state["analysis"].notes
    notes += [f"Problem: {e}" for e in state.get("errors", [])]
    return notes


# ---------------- node ----------------

def write_brief(state: ScoutState):
    a = state["assessment"]
    plan = state["search_plan"]
    role = plan.title_variants[0] if plan else a.interpreted_role
    location = a.interpreted_location or (plan.location if plan else "")
    analysis = state.get("analysis")
    facts = build_facts(analysis, role) if analysis else []
    facts_by_id = {f.id: f for f in facts}

    notes = build_run_notes(state)
    links = [PostingLink(title=p.title, company=p.company, url=p.url) for p in state.get("postings", [])[:5]]
    base = {
        "role": role,
        "location": location,
        "currency": config.ADZUNA_COUNTRIES.get(plan.country_code or "", ""),
        "facts": facts,
        "example_postings": links,
    }

    draft = None
    if facts:
        fact_lines = "\n".join(f"{f.id} [{f.topic}, confidence {f.confidence}]: {f.text}" for f in facts)
        messages = [
            SystemMessage(prompts.BRIEF_SYSTEM.format(must_have=config.MUST_HAVE_SKILL_SHARE)),
            HumanMessage(prompts.BRIEF_USER.format(role=role, location=location, facts=fact_lines)),
        ]
        try:
            draft = get_writer().invoke(messages)
        except Exception as e:
            notes.append(f"The brief writer failed ({type(e).__name__}), so this brief lists the facts directly.")

    if draft is None:
        brief = MarketBrief(
            **base,
            summary=plain_summary(facts, role, location),
            demand=facts_as_insights(facts, "demand"),
            pay=facts_as_insights(facts, "pay"),
            skills=facts_as_insights(facts, "skills"),
            run_notes=notes,
            written_by="fallback",
        )
        return {"brief": brief}

    summary = draft.summary.strip()
    bad = unknown_numbers(summary, facts)
    if bad:
        notes.append(f"The written summary had numbers not found in the evidence ({', '.join(bad)}), "
                     "so a plain summary is used.")
        summary = plain_summary(facts, role, location)

    brief = MarketBrief(
        **base,
        summary=summary,
        demand=check_insights(draft.demand, facts_by_id, notes),
        pay=check_insights(draft.pay, facts_by_id, notes),
        skills=check_insights(draft.skills, facts_by_id, notes),
        outlook=check_insights(draft.outlook, facts_by_id, notes),
        run_notes=notes,
    )
    return {"brief": brief}
