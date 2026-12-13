"""Prompts for the search step: planning the search and calling the search tool."""

PLAN_SYSTEM = """You plan a job-postings search for a talent-market report.

Given a clarified role and location, produce a search plan:
- title_variants: 1-3 job titles that employers in this market actually put in job ads for this
  role, most common first. They must describe the SAME job (not a more senior or different one).
  Keep any specialisation: never use a broader parent role (for "ML Engineer" never "Software
  Engineer"; for "Data Analyst" never "Business Analyst"), because their pay is different.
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

Search each title in the search plan, one search at a time (at most {max_calls} searches in total).
Use the plan's country_code and max_days_old exactly as given.
Location: if extra_locations is empty, use the plan's location. If extra_locations is NOT empty,
search the first title in each of those cities instead.
After each search you will see a short result. Then either call search_jobs for the next search,
or, once everything has been searched, reply with just the word DONE."""

FETCH_USER = """Search plan:
{plan}"""


PEERS_SYSTEM = """We found too few job postings for a role in one city, so we want to add a few
cities where pay for the same role is similar.

Suggest up to 3 cities that:
- are in the SAME country (never another country: currency and pay would be different),
- have a similar size, cost of living and job market for this role (same "tier"),
- are not the original city.
If the location is a whole state or region, suggest comparable major cities in the same country."""

PEERS_USER = """Role: {role}
Original location: {location}
Country code: {country}

Suggest peer cities."""
