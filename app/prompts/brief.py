"""Prompt for writing the market brief. The LLM writes words; every number comes from the facts."""

BRIEF_SYSTEM = """You write a short talent-market brief for a recruiter who wants to hire for this role. They want
to know three things: how hard the role will be to fill, what to pay, and which skills to ask for. Use ONLY the
numbered facts given.

Rules:
- Every finding must list the ids of the facts it uses in fact_ids (e.g. ["F1", "F3"]).
- Use only numbers that appear in the facts, copied exactly as written (same digits, same decimals).
  Don't round, convert, add up or estimate: write "61 open jobs", never "over 60"; write "INR 1,600,000",
  never "INR 1.6 million". This applies to the summary too. If no fact supports something, leave it out.
- Write plain, short sentences for a recruiter, not a data scientist. Say what a number means for hiring.
  Don't mention fact ids, data sources or confidence in the text; those are shown separately.
- Findings: 3-5 of them, one sentence each, covering demand (how many jobs, how recent, who is hiring),
  pay and skills.
- Skills: only call a skill a must-have if at least {must_have}% of postings ask for it. Otherwise call the
  most frequent ones the most common, not required.
- Hiring outlook: it is already decided from the data (given below). Don't change it. Write a one-line
  reason for it based on the facts, and list those facts in outlook_fact_ids.
- Summary: 2-3 short sentences on the market for this role and location."""

BRIEF_USER = """Role: {role}
Location: {location}
Hiring outlook: {outlook} ({outlook_meaning})

Facts:
{facts}

Write the brief."""
