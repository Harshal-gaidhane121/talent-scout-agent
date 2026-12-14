"""The search_jobs tool: the function the LLM is allowed to call to get job postings."""

from langchain_core.tools import tool

from app import config
from app.services import adzuna
from app.utils.postings import parse_posting


@tool(response_format="content_and_artifact", parse_docstring=True)
def search_jobs(title: str, location: str, country_code: str, max_days_old: int = 30):
    """Search recent job postings on Adzuna for one job title.

    Args:
        title: Job title to search for, e.g. "Data Analyst".
        location: City or region, e.g. "Bangalore". Use "" for the whole country.
        country_code: Two-letter country code, e.g. "in", "us", "gb".
        max_days_old: Only return postings from the last N days.
    """
    # content  = short text summary (what an LLM would read)
    # artifact = the actual postings (goes into our state, never into the LLM prompt)
    if config.JOBS_SOURCE == "sample":
        source = "SAMPLE FILE"
        # behave like the real API: the sample only has Bangalore postings, so any other place gets
        # nothing. Otherwise a search for Pune would show Bangalore's numbers as Pune's.
        data = adzuna.load_sample() if is_sample_place(location, country_code) else {"results": [], "count": 0}
    else:
        params = {
            # title_only: match the words in the job TITLE only. With "what", Adzuna also matches
            # descriptions, and in a live test 36 of 50 "Data Analyst" results were other jobs.
            "title_only": title,
            "max_days_old": max_days_old,
            "results_per_page": config.ADZUNA_RESULTS_PER_PAGE,
            "sort_by": "date",
        }
        if location:
            params["where"] = location
        try:
            data = adzuna.call_adzuna(country_code.lower(), params)
        except adzuna.AdzunaError as e:
            text = f"Search failed for '{title}' in '{location or 'whole country'}': {e}"
            return text, {"postings": [], "total_count": 0, "error": text}
        source = "Adzuna"
        if data.get("_from_cache_fetched_at"):
            source = f"Adzuna (saved copy fetched at {data['_from_cache_fetched_at'][:16].replace('T', ' ')} UTC)"

    postings = [parse_posting(r) for r in data.get("results", [])]
    total = int(data.get("count") or 0)
    text = (
        f"{source}: got {len(postings)} postings for '{title}' in "
        f"'{location or 'whole country'}' ({total} matching in total)"
    )
    return text, {"postings": postings, "total_count": total, "error": None}


def is_sample_place(location, country_code):
    place = location.lower()
    return country_code.lower() == config.SAMPLE_COUNTRY and any(name in place for name in config.SAMPLE_CITY_NAMES)
