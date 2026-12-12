"""Prompts for the search step: planning the search and calling the search tool."""

PLAN_SYSTEM = """You plan a job-postings search for a talent-market report.

Given a clarified role and location, produce a search plan:
- title_variants: 1-3 job titles that employers in this market actually put in job ads for this
  role, most common first. They must describe the SAME job (not a more senior or different one).
  Include a seniority word only if the user asked for a seniority.
- location: the city or region exactly as a job site would understand it. Use "" (empty) if the
  user wants the whole country.
- country_code: copy it from the input.
- max_days_old: 30 unless the user asked otherwise.
- target_postings: 100."""

PLAN_USER = """Role: {role}
Location: {location}
Country code: {country}
Seniority: {seniority}

Clarification answers:
{qa}

Make the search plan."""


FETCH_SYSTEM = """You collect job postings using the search_jobs tool.

Search the titles in the search plan one at a time (at most {max_calls} searches in total).
Use the plan's location, country_code and max_days_old exactly as given.
After each search you will see a short result. Then either call search_jobs for the next title
in the plan, or, once every title has been searched, reply with just the word DONE."""

FETCH_USER = """Search plan:
{plan}"""
