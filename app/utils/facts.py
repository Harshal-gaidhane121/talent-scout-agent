"""Turn the analysis numbers into numbered facts (F1, F2...) that the brief must cite.

The LLM never calculates anything: it only sees these sentences and refers to them by id.
Each fact also says how many postings (or salaries) it is based on, so the brief can show it.
"""

from app.schemas.analysis import MarketAnalysis
from app.schemas.brief import Fact


def money(value, currency):
    return f"{currency} {value:,.0f}"


def build_facts(analysis: MarketAnalysis, role: str, where: str = ""):
    """where: the places searched, e.g. "Pune" or "Pune, Bengaluru and Mumbai" after widening."""
    facts = []
    d = analysis.demand
    if d.postings_analysed == 0:
        # no relevant postings: the API's total alone would make us claim demand we can't back up
        return facts
    n = d.postings_analysed

    def add(topic, text, confidence, based_on, kind="postings", posting_ids=None):
        facts.append(Fact(id=f"F{len(facts) + 1}", topic=topic, text=text, confidence=confidence,
                          based_on=based_on, based_on_kind=kind, posting_ids=posting_ids or []))

    # ---- demand ----
    if d.market_total:
        in_where = f" in {where}" if where else ""
        add("demand", f"At least {d.market_total} open jobs{in_where} have '{role}' in the title.", d.confidence, n)
    add("demand", f"The {n} postings analysed come from {d.companies_hiring} different companies.", d.confidence, n)
    add("demand", f"{d.posted_recently} of the {n} postings ({d.recent_share}%) were posted in the last 7 days.",
        d.confidence, n)
    if d.top_companies:
        names = ", ".join(f"{c.company} ({c.postings})" for c in d.top_companies)
        add("demand", f"Companies with the most postings: {names}.", d.confidence, n)

    # ---- pay ----
    s = analysis.salary
    if s:
        shown = s.postings_with_salary + len(s.left_out)  # odd salaries were still shown, just not usable
        share = round(100 * shown / n, 1)
        add("pay", f"{shown} of the {n} postings ({share}%) show a salary.", d.confidence, n)
        add("pay", f"Median posted pay is {money(s.median, s.currency)} a year.",
            s.confidence, s.postings_with_salary, "salaries", s.posting_ids)
        add("pay", f"The middle half of posted salaries is between {money(s.p25, s.currency)} "
            f"and {money(s.p75, s.currency)} a year.", s.confidence, s.postings_with_salary, "salaries", s.posting_ids)
        add("pay", f"Posted pay ranges from {money(s.lowest, s.currency)} to {money(s.highest, s.currency)} a year.",
            s.confidence, s.postings_with_salary, "salaries", s.posting_ids)
    else:
        add("pay", f"None of the {n} postings show a salary.", d.confidence, n)

    # ---- skills ----
    read = analysis.skills_read if analysis.skills_read is not None else n
    for k in analysis.skills:
        add("skills", f"{k.skill} is asked for in {k.postings} of {read} postings ({k.share}%).",
            k.confidence, read, "postings", k.posting_ids)

    return facts
