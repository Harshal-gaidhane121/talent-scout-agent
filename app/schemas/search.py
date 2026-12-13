"""Schemas for the search step: the search plan and a job posting."""

from typing import Optional

from pydantic import BaseModel, Field


class SearchPlan(BaseModel):
    """LLM structured output: how we will search for postings."""

    title_variants: list[str] = Field(
        description="1-3 job titles employers actually use for this exact role in this market, "
        "most common first. E.g. ['Machine Learning Engineer', 'ML Engineer', 'AI Engineer']."
    )
    location: str = Field(
        description="City or region to search, e.g. 'Bangalore' or 'Texas'. "
        "Empty string means the whole country."
    )
    country_code: Optional[str] = Field(
        default=None, description="Two-letter country code. Copy it from the input."
    )
    max_days_old: int = Field(default=30, description="Only postings from the last N days.")
    target_postings: int = Field(default=100, description="How many postings we'd like to analyse.")
    use_synonyms: bool = Field(
        default=False,
        description="Leave false. The first search uses only the main title; the system turns "
        "this on if it finds too few postings.",
    )
    extra_locations: list[str] = Field(
        default_factory=list,
        description="Leave empty. Filled by the system when it widens the search to peer cities.",
    )


class PeerCities(BaseModel):
    """LLM structured output: cities with similar pay levels, used to widen a thin search."""

    cities: list[str] = Field(
        description="Up to 3 cities in the SAME country where pay for this role is similar."
    )


class Posting(BaseModel):
    """One job posting, cleaned up from the Adzuna response."""

    id: str
    title: str
    company: str
    location: str
    created: str  # date posted, e.g. "2026-11-06T08:53:55Z"
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_is_predicted: bool = False  # True = Adzuna's estimate, not real disclosed pay
    contract_time: Optional[str] = None  # full_time / part_time
    description: str = ""  # Adzuna cuts this to ~500 characters
    url: str = ""
