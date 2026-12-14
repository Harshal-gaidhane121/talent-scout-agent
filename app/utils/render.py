"""Turn a MarketBrief into Markdown for the reader. Plain Python, so the layout is the same on every run.

The evidence (facts with posting ids) and example postings stay in the JSON for anyone who wants to check.
"""

from app.schemas.brief import MarketBrief


def tag(insight):
    """'(high confidence, 48 postings)': how much data is behind a finding."""
    return f"_({insight.confidence} confidence, {insight.based_on} {insight.based_on_kind})_"


def to_markdown(brief: MarketBrief):
    lines = [f"# {brief.role}, {brief.location}", ""]

    if brief.outlook:
        lines += [f"**Hiring outlook: {brief.outlook}.** {brief.outlook_reason}", ""]
    else:
        lines += ["**Hiring outlook:** not enough data to judge.", ""]
    lines += [brief.summary, ""]

    r = brief.recommendations
    if r:
        lines.append("## Recommendations")
        lines.append(f"- Job title: {r.job_title}")
        lines.append(f"- Salary band: {r.salary_band} (middle half of posted salaries)" if r.salary_band
                     else "- Salary band: not enough salary data in the postings")
        if r.lead_skills:
            lines.append(f"- Lead the job description with: {', '.join(r.lead_skills)}")
        lines.append("")

    if brief.findings:
        lines.append("## Key findings")
        lines += [f"- {i.text} {tag(i)}" for i in brief.findings]
        lines.append("")

    lines.append("## About this data")
    lines += [f"- {note}" for note in brief.run_notes]
    if brief.problems:
        lines.append("- Some steps had problems and used a simpler fallback; the details are in the JSON download.")
    return "\n".join(lines) + "\n"
