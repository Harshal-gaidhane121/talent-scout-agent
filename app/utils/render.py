"""Turn a MarketBrief into Markdown. Plain Python, so the layout is the same on every run."""

from app.schemas.brief import MarketBrief

SECTIONS = [
    ("demand", "Open postings and demand"),
    ("pay", "Pay"),
    ("skills", "Top skills"),
    ("outlook", "Hiring outlook"),
]


def insight_line(insight):
    sources = ", ".join(insight.fact_ids)
    return f"- {insight.text} _[{insight.confidence} confidence; evidence: {sources}]_"


def to_markdown(brief: MarketBrief):
    lines = [f"# Talent market brief: {brief.role}, {brief.location}", "", brief.summary, ""]

    for key, title in SECTIONS:
        insights = getattr(brief, key)
        lines.append(f"## {title}")
        if insights:
            lines += [insight_line(i) for i in insights]
        else:
            lines.append("- Not enough data for this section.")
        lines.append("")

    if brief.facts:
        lines.append("## Evidence")
        for f in brief.facts:
            count = f" (from {len(f.posting_ids)} postings)" if f.posting_ids else ""
            lines.append(f"- **{f.id}** {f.text}{count} _[{f.confidence}]_")
        lines.append("")

    if brief.example_postings:
        lines.append("## Example postings")
        for p in brief.example_postings:
            title = f"[{p.title}]({p.url})" if p.url else p.title
            lines.append(f"- {title}, {p.company}")
        lines.append("")

    lines.append("## Run notes")
    lines += [f"- {note}" for note in brief.run_notes]
    if brief.written_by == "fallback":
        lines.append("- This brief was written without the LLM.")
    return "\n".join(lines) + "\n"
