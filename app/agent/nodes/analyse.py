"""Analysis step: turn the postings into numbers the brief can cite.

extract_skills  runs once per batch of postings, all batches at the same time (Send API)
compute_stats   runs after every batch is done; pay, skills and demand, all in Python
"""

from langchain_core.messages import HumanMessage, SystemMessage

from app import config
from app.agent.state import ScoutState
from app.prompts import analyse as prompts
from app.schemas.analysis import MarketAnalysis, SkillBatch
from app.services.llm import get_llm
from app.utils import stats


# ---------------- extract_skills (one batch) ----------------

def get_skill_extractor():
    # the smaller model is enough for picking out skill names; the big one is the backup
    main = get_llm(config.SKILLS_MODEL).with_structured_output(SkillBatch)
    backup = get_llm(config.PRIMARY_MODEL).with_structured_output(SkillBatch)
    return main.with_retry(stop_after_attempt=2).with_fallbacks([backup])


def format_postings(batch):
    lines = []
    for p in batch:
        lines.append(f"[id: {p.id}] {p.title} at {p.company}\n{p.description}")
    return "\n\n".join(lines)


def extract_skills(state: ScoutState):
    """Gets ONLY its own batch (from the Send), not the whole state."""
    batch = state["skill_batch"]
    role = state.get("skill_role", "")
    messages = [
        SystemMessage(prompts.SKILLS_SYSTEM),
        HumanMessage(prompts.SKILLS_USER.format(role=role, postings=format_postings(batch))),
    ]
    try:
        result = get_skill_extractor().invoke(messages)
    except Exception as e:
        return {"errors": [f"extract_skills: a batch of {len(batch)} postings failed ({type(e).__name__})"]}

    # keep only ids that were really in this batch, so the LLM can't invent evidence
    batch_ids = {p.id for p in batch}
    kept = [item for item in result.postings if item.posting_id in batch_ids]
    return {"posting_skills": kept}


# ---------------- compute_stats ----------------

def compute_stats(state: ScoutState):
    postings = state.get("postings", [])
    plan = state["search_plan"]
    used_peers = bool(plan.extra_locations)
    currency = config.ADZUNA_COUNTRIES.get(plan.country_code or "", "")

    notes = []
    if postings:
        notes.append("Skills come from the first ~500 characters of each description (all that Adzuna returns).")
    asked_currency = state["assessment"].currency if state.get("assessment") else None
    if asked_currency and currency and asked_currency.upper() != currency:
        notes.append(f"Pay is shown in {currency} (the job market's currency), not {asked_currency}.")

    salary = stats.salary_stats(postings, currency, used_peers)
    if postings and salary is None:
        notes.append("None of the postings showed a real salary, so there are no pay figures.")

    analysis = MarketAnalysis(
        salary=salary,
        skills=stats.skill_stats(state.get("posting_skills", []), len(postings), used_peers),
        demand=stats.demand_stats(postings, state.get("market_total", 0), used_peers),
        used_peer_cities=used_peers,
        notes=notes,
    )
    return {"analysis": analysis}
