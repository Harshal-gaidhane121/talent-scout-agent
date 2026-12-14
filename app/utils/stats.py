"""Plain Python maths for the analysis step. No LLM here: every number must be traceable."""

import statistics
from collections import Counter
from datetime import datetime, timedelta, timezone

from app import config
from app.schemas.analysis import CompanyCount, DemandStats, SalaryStats, SkillStat


def confidence_for(count, used_peer_cities=False):
    """How much we trust a number, from how many data points it was calculated from.

    30+ -> high, 10-29 -> medium, under 10 -> low.
    One level lower if we had to add postings from peer cities (pay there is similar, not equal).
    """
    if count >= config.HIGH_CONFIDENCE_MIN:
        level = "high"
    elif count >= config.MEDIUM_CONFIDENCE_MIN:
        level = "medium"
    else:
        level = "low"
    if used_peer_cities:
        level = {"high": "medium", "medium": "low", "low": "low"}[level]
    return level


# ---------------- pay ----------------

def yearly_pay(posting):
    """Midpoint of the posted salary range, or None if we can't use this posting.

    Adzuna already gives salaries per year. We skip Adzuna's own estimates
    (salary_is_predicted) because they are not what the employer actually offered.
    """
    if posting.salary_is_predicted:
        return None
    low, high = posting.salary_min, posting.salary_max
    if not low and not high:
        return None
    if not low:
        # "0 to 15 lakh" really means "up to 15 lakh", so the midpoint (7.5) would be wrong
        return high
    if not high:
        return low
    return (low + high) / 2


def salary_stats(postings, currency, used_peer_cities=False):
    """Median and middle-50% range of yearly pay. None if no posting shows a real salary."""
    paid = [(p.id, yearly_pay(p)) for p in postings]
    paid = [(pid, pay) for pid, pay in paid if pay]
    if not paid:
        return None

    # Some postings have impossible salaries (INR 100 a year is a typo or a monthly/hourly figure).
    # One such value would pull the whole range down, so drop salaries far away from the median.
    middle = statistics.median(pay for _, pay in paid)
    factor = config.SALARY_OUTLIER_FACTOR
    left_out = sorted(pay for _, pay in paid if not middle / factor <= pay <= middle * factor)
    paid = [(pid, pay) for pid, pay in paid if middle / factor <= pay <= middle * factor]

    values = sorted(pay for _, pay in paid)
    if len(values) >= 2:
        # quantiles(n=4) gives the 3 cut points: 25%, 50%, 75%
        p25, _, p75 = statistics.quantiles(values, n=4, method="inclusive")
    else:
        p25 = p75 = values[0]

    return SalaryStats(
        currency=currency,
        postings_with_salary=len(values),
        median=round(statistics.median(values)),
        p25=round(p25),
        p75=round(p75),
        lowest=round(values[0]),
        highest=round(values[-1]),
        confidence=confidence_for(len(values), used_peer_cities),
        posting_ids=[pid for pid, _ in paid],
        left_out=left_out,
    )


# ---------------- skills ----------------

# different ways the LLM may write the same skill -> one name
SKILL_ALIASES = {
    "ms excel": "Excel", "microsoft excel": "Excel", "advanced excel": "Excel",
    "powerbi": "Power BI", "microsoft power bi": "Power BI",
    "python programming": "Python", "sql queries": "SQL", "mysql": "MySQL",
    "communication skills": "Communication", "machine learning (ml)": "Machine Learning",
    "ml": "Machine Learning", "aws cloud": "AWS", "amazon web services": "AWS",
}


def clean_skill(name):
    name = " ".join(name.strip().split())
    if not name:
        return ""
    if name.lower() in SKILL_ALIASES:
        return SKILL_ALIASES[name.lower()]
    # keep short names like SQL / AWS as they are, otherwise use Title Case
    return name if name.isupper() else name[0].upper() + name[1:]


def skill_stats(skills_per_posting, postings_analysed, used_peer_cities=False):
    """skills_per_posting: list of PostingSkills from the LLM. Counts each skill once per posting."""
    found_in = {}  # skill -> set of posting ids
    names = {}  # lower-case skill -> how we display it (first spelling we saw)
    for item in skills_per_posting:
        for raw in item.skills:
            skill = clean_skill(raw)
            if not skill:
                continue
            key = skill.lower()
            names.setdefault(key, skill)
            found_in.setdefault(key, set()).add(item.posting_id)

    ranked = sorted(found_in.items(), key=lambda kv: len(kv[1]), reverse=True)
    result = []
    for key, ids in ranked[: config.TOP_SKILLS]:
        result.append(SkillStat(
            skill=names[key],
            postings=len(ids),
            share=round(100 * len(ids) / postings_analysed, 1) if postings_analysed else 0.0,
            # confidence comes from how many postings we read, not how many mention the skill
            confidence=confidence_for(postings_analysed, used_peer_cities),
            posting_ids=sorted(ids),
        ))
    return result


# ---------------- demand ----------------

def parse_date(text):
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


def demand_stats(postings, market_total, used_peer_cities=False, today=None):
    today = today or datetime.now(timezone.utc)
    cutoff = today - timedelta(days=config.FRESH_DAYS)

    companies = Counter(p.company for p in postings if p.company and p.company != "Unknown")
    recent = 0
    for p in postings:
        created = parse_date(p.created)
        if created and created >= cutoff:
            recent += 1

    return DemandStats(
        market_total=market_total,
        postings_analysed=len(postings),
        companies_hiring=len(companies),
        top_companies=[CompanyCount(company=c, postings=n) for c, n in companies.most_common(config.TOP_COMPANIES)],
        posted_recently=recent,
        recent_share=round(100 * recent / len(postings), 1) if postings else 0.0,
        confidence=confidence_for(len(postings), used_peer_cities),
    )
