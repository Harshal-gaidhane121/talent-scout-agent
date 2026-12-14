"""Analysis step: turn the postings into numbers the brief can cite.

extract_skills  runs once per batch of postings, all batches at the same time (Send API)
compute_stats   runs after every batch is done; pay, skills and demand, all in Python
"""

import json
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from app import config
from app.agent.state import ScoutState
from app.prompts import analyse as prompts
from app.schemas.analysis import MarketAnalysis, PostingSkills, SkillBatch
from app.services.llm import get_llm
from app.utils import stats


# ---------------- extract_skills (one batch) ----------------

def get_skill_extractor():
    # the smaller model is enough for picking out skill names; the big one is the backup
    main = get_llm(config.SKILLS_MODEL).with_structured_output(SkillBatch)
    backup = get_llm(config.PRIMARY_MODEL).with_structured_output(SkillBatch)
    # the backup retries too: parallel batches can hit its per-minute limit at the same moment
    return main.with_retry(stop_after_attempt=2).with_fallbacks([backup.with_retry(stop_after_attempt=3)])


def format_postings(batch):
    """Only what the LLM needs to find skills: id, title and the description with extra spaces removed.
    Fewer characters in the prompt means fewer tokens."""
    lines = []
    for p in batch:
        text = " ".join(p.description.split())[: config.SKILL_TEXT_CHARS]
        lines.append(f"[id: {p.id}] {p.title}\n{text}")
    return "\n\n".join(lines)


def skill_file(posting_id):
    # one small file per posting, so batches running at the same time never write the same file
    safe = "".join(c for c in posting_id if c.isalnum() or c in "-_")
    return Path(config.SKILL_CACHE_DIR) / f"{safe}.json"


def read_saved_skills(batch):
    """Split a batch into postings we already read before (saved skills) and new ones."""
    known, new = [], []
    for p in batch:
        f = skill_file(p.id)
        if f.exists():
            try:
                known.append(PostingSkills(posting_id=p.id, skills=json.loads(f.read_text(encoding="utf-8"))))
                continue
            except (ValueError, OSError):
                pass  # a broken file: read the posting again
        new.append(p)
    return known, new


def save_skills(items):
    folder = Path(config.SKILL_CACHE_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    for item in items:
        skill_file(item.posting_id).write_text(json.dumps(item.skills), encoding="utf-8")


def extract_skills(state: ScoutState):
    """Gets ONLY its own batch (from the Send), not the whole state.

    A posting's skills never change, so they are saved and the LLM only reads postings it hasn't seen.
    Searching the same city again, or re-running a sample, then costs no tokens for this step.
    """
    known, batch = read_saved_skills(state["skill_batch"])
    if not batch:
        return {"posting_skills": known}

    role = state.get("skill_role", "")
    messages = [
        SystemMessage(prompts.SKILLS_SYSTEM),
        HumanMessage(prompts.SKILLS_USER.format(role=role, postings=format_postings(batch))),
    ]
    try:
        result = get_skill_extractor().invoke(messages)
    except Exception as e:
        update = {"errors": [f"extract_skills: a batch of {len(batch)} postings failed ({type(e).__name__})"]}
        if known:
            update["posting_skills"] = known
        return update

    # keep only ids that were really in this batch, so the LLM can't invent evidence
    batch_ids = {p.id for p in batch}
    kept = [item for item in result.postings if item.posting_id in batch_ids]
    # a posting the LLM skipped was still read: it just had no skills, so it still counts in the shares
    seen = {item.posting_id for item in kept}
    kept += [PostingSkills(posting_id=p.id, skills=[]) for p in batch if p.id not in seen]
    save_skills(kept)
    return {"posting_skills": known + kept}


# ---------------- compute_stats ----------------

def compute_stats(state: ScoutState):
    postings = state.get("postings", [])
    plan = state["search_plan"]
    used_peers = bool(plan.extra_locations)
    currency = config.ADZUNA_COUNTRIES.get(plan.country_code or "", "")

    notes = []
    if postings:
        notes.append("Skills are read from the first ~500 characters of each job ad (the job site only shares that much).")
    asked_currency = state["assessment"].currency if state.get("assessment") else None
    if asked_currency and currency and asked_currency.upper() != currency:
        notes.append(f"Pay is shown in {currency} (the job market's currency), not {asked_currency}.")

    # if a skill batch failed, its postings were not read: count shares only over the ones we read
    posting_skills = state.get("posting_skills", [])
    skills_read = len({item.posting_id for item in posting_skills})
    if postings and skills_read < len(postings):
        notes.append(f"Skills were read from {skills_read} of the {len(postings)} postings "
                     "(part of the skill analysis failed).")

    salary = stats.salary_stats(postings, currency, used_peers)
    if postings and salary is None:
        notes.append("None of the postings showed a real salary, so there are no pay figures.")
    if salary and salary.left_out:
        odd = ", ".join(f"{salary.currency} {value:,.0f}" for value in salary.left_out)
        notes.append(f"Left out {len(salary.left_out)} posted salary(ies) that looked like errors "
                     f"(far from the others): {odd}.")

    analysis = MarketAnalysis(
        salary=salary,
        skills=stats.skill_stats(posting_skills, skills_read, used_peers),
        skills_read=skills_read,
        demand=stats.demand_stats(postings, state.get("market_total", 0), used_peers),
        used_peer_cities=used_peers,
        notes=notes,
    )
    return {"analysis": analysis}
