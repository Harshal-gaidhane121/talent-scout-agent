"""Cleaning up raw job postings: turning Adzuna's JSON into Posting objects and removing duplicates."""

import re

from app.schemas.search import Posting


def clean_text(text):
    # Adzuna sometimes puts HTML tags like <strong> in titles and descriptions
    text = re.sub(r"<[^>]+>", "", text or "")
    return " ".join(text.split())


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
        url=raw.get("redirect_url") or "",
    )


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
