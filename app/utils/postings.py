"""Cleaning up raw job postings: turning Adzuna's JSON into Posting objects and removing duplicates."""

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from app.schemas.search import Posting


def clean_text(text):
    # Adzuna sometimes puts HTML tags like <strong> in titles and descriptions
    text = re.sub(r"<[^>]+>", "", text or "")
    return " ".join(text.split())


def clean_url(url):
    """Remove tracking parameters from a job link.

    Adzuna puts our app_id in every link (utm_source=<app_id>). Links end up in the brief and
    in samples/ on GitHub, so we strip them. The link still opens the same job.
    """
    if not url:
        return ""
    parts = urlsplit(url)
    kept = [(k, v) for k, v in parse_qsl(parts.query) if not k.startswith("utm_")]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(kept), ""))


def parse_posting(raw):
    """Convert one Adzuna result (dict) into a Posting. Missing fields get safe defaults."""
    company = (raw.get("company") or {}).get("display_name") or "Unknown"
    location = (raw.get("location") or {}).get("display_name") or ""
    return Posting(
        id=str(raw.get("id", "")),
        title=clean_text(raw.get("title")),
        company=clean_text(company),
        location=location,
        created=raw.get("created") or "",
        salary_min=raw.get("salary_min"),
        salary_max=raw.get("salary_max"),
        salary_is_predicted=str(raw.get("salary_is_predicted", "0")) == "1",
        contract_time=raw.get("contract_time"),
        description=clean_text(raw.get("description")),
        url=clean_url(raw.get("redirect_url")),
    )


# words that don't change what the job is, so we ignore them when matching titles
IGNORED_WORDS = {
    "senior", "sr", "junior", "jr", "lead", "principal", "staff", "associate", "trainee",
    "intern", "i", "ii", "iii", "iv", "the", "a", "an", "of", "and", "for", "in",
}


def key_words(title):
    words = re.findall(r"[a-z0-9+#]+", title.lower())
    return {w for w in words if w not in IGNORED_WORDS}


def is_relevant(posting_title, search_titles):
    """True if the posting's title contains all key words of at least one of our search titles.

    "Senior Data Analyst - Reporting" matches "Data Analyst".
    "Sales Executive" (returned because its description mentions data) does not.
    "Frontend Developer" never matches "Machine Learning Engineer".
    """
    words = key_words(posting_title)
    # also accept plurals: "analysts" counts as "analyst"
    words = words | {w[:-1] for w in words if w.endswith("s")}
    for title in search_titles:
        needed = key_words(title)
        if needed and needed.issubset(words):
            return True
    return False


def remove_duplicates(postings):
    """Keep each job once.

    1. Same Adzuna id -> same job (happens when two title searches return it).
    2. Same title + company + location + same start of description -> same job posted twice.
    Two postings from the same company with DIFFERENT descriptions are kept: they can be real
    separate openings (e.g. IBM hiring two Data Analysts for different teams).
    """
    seen_ids = set()
    seen_keys = set()
    unique = []
    for p in postings:
        key = (p.title.lower(), p.company.lower(), p.location.lower(), p.description[:150].lower())
        if p.id in seen_ids or key in seen_keys:
            continue
        seen_ids.add(p.id)
        seen_keys.add(key)
        unique.append(p)
    return unique
