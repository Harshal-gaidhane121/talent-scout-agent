"""Turn the analysis numbers into numbered facts (F1, F2...) that the brief must cite.

The LLM never calculates anything: it only sees these sentences and refers to them by id.
"""

from app.schemas.analysis import MarketAnalysis
from app.schemas.brief import Fact


def money(value, currency):
    return f"{currency} {value:,.0f}"


def build_facts(analysis: MarketAnalysis, role: str):
    facts = []
    if analysis.demand.postings_analysed == 0:
        # no relevant postings: Adzuna's total alone would make us claim demand we can't back up
        return facts

    def add(topic, text, confidence, posting_ids=None):
        facts.append(Fact(id=f"F{len(facts) + 1}", topic=topic, text=text,
                          confidence=confidence, posting_ids=posting_ids or []))

    # ---- demand ----
    d = analysis.demand
    if d.market_total:
        add("demand", f"Adzuna lists at least {d.market_total} open jobs with '{role}' in the job title.", d.confidence)
    if d.postings_analysed:
        add("demand", f"The {d.postings_analysed} postings analysed come from {d.companies_hiring} different companies.",
            d.confidence)
        add("demand", f"{d.posted_recently} of the {d.postings_analysed} postings ({d.recent_share}%) "
            f"were posted in the last 7 days.", d.confidence)
    if d.top_companies:
        names = ", ".join(f"{c.company} ({c.postings})" for c in d.top_companies)
        add("demand", f"Companies with the most postings: {names}.", d.confidence)

    # ---- pay ----
    s = analysis.salary
    if s:
        ids = s.posting_ids
        add("pay", f"Median posted pay is {money(s.median, s.currency)} a year, "
            f"from {s.postings_with_salary} postings that show a salary.", s.confidence, ids)
        add("pay", f"The middle half of those postings pay between {money(s.p25, s.currency)} "
            f"and {money(s.p75, s.currency)} a year.", s.confidence, ids)
        add("pay", f"Posted pay ranges from {money(s.lowest, s.currency)} to {money(s.highest, s.currency)} a year.",
            s.confidence, ids)

    # ---- skills ----
    for k in analysis.skills:
        add("skills", f"{k.skill} is asked for in {k.postings} of {d.postings_analysed} postings ({k.share}%).",
            k.confidence, k.posting_ids)

    return facts
