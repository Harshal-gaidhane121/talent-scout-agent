"""Schemas for the analysis step: skills the LLM extracts, and the numbers Python calculates."""

from typing import Literal, Optional

from pydantic import BaseModel, Field

Confidence = Literal["high", "medium", "low"]


# ---- LLM structured output: skills per posting ----

class PostingSkills(BaseModel):
    posting_id: str = Field(description="The id of the posting, copied exactly from the input.")
    skills: list[str] = Field(
        description="Skills, tools and technologies the posting asks for, as short common names, "
        "e.g. 'SQL', 'Python', 'Power BI', 'Excel', 'Communication'. Empty list if none are mentioned."
    )


class SkillBatch(BaseModel):
    postings: list[PostingSkills] = Field(description="One entry per posting in the input.")


# ---- numbers calculated in Python (no LLM) ----

class SalaryStats(BaseModel):
    currency: str
    postings_with_salary: int  # only salaries the employer posted, not Adzuna's estimates
    median: float  # yearly
    p25: float  # 25% of postings pay less than this
    p75: float  # 75% of postings pay less than this
    lowest: float
    highest: float
    confidence: Confidence
    posting_ids: list[str]  # evidence: which postings these numbers come from
    left_out: list[float] = []  # posted salaries dropped as impossible (e.g. INR 100 a year)


class SkillStat(BaseModel):
    skill: str
    postings: int  # how many postings mention it
    share: float  # percent of analysed postings, e.g. 62.5
    confidence: Confidence
    posting_ids: list[str]


class CompanyCount(BaseModel):
    company: str
    postings: int


class DemandStats(BaseModel):
    market_total: int  # Adzuna's count of matching jobs: "at least" this many are open
    postings_analysed: int
    companies_hiring: int  # distinct companies in the analysed postings
    top_companies: list[CompanyCount]
    posted_recently: int  # posted in the last FRESH_DAYS days
    recent_share: float  # percent of analysed postings
    confidence: Confidence


class MarketAnalysis(BaseModel):
    salary: Optional[SalaryStats] = None  # None when no posting shows a real salary
    skills: list[SkillStat] = []
    skills_read: Optional[int] = None  # postings whose skills were read (fewer if a batch failed)
    demand: DemandStats
    used_peer_cities: bool = False  # confidence is one level lower when True
    notes: list[str] = []  # caveats for the run notes
