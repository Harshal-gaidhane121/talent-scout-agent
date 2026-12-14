"""Schemas for the final market brief.

Fact        a number Python calculated, with an id (F1, F2...) and how many postings it is based on
BriefDraft  what the LLM writes (structured output); every finding must cite fact ids
MarketBrief the checked brief we return. Confidence, posting counts and the recommended salary band
            are set by Python, not the LLM.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.schemas.analysis import Confidence

Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


class Fact(BaseModel):
    id: str  # "F1"
    topic: Literal["demand", "pay", "skills"]
    text: str  # e.g. "SQL is asked for in 16 of 48 postings (33.3%)."
    confidence: Confidence
    based_on: int  # how many postings (or salaries) this number comes from
    based_on_kind: Literal["postings", "salaries"] = "postings"
    posting_ids: list[str] = []  # evidence: which postings, so every number can be traced back


# ---- LLM structured output ----

class DraftInsight(BaseModel):
    text: str = Field(description="One short sentence for a recruiter. Copy numbers exactly from the facts.")
    fact_ids: list[str] = Field(description="Ids of the facts this finding is based on, e.g. ['F1', 'F3'].")


class BriefDraft(BaseModel):
    summary: str = Field(description="2-3 short sentences: how big the market is, what it pays, what skills matter.")
    findings: list[DraftInsight] = Field(
        description="3-5 key findings, one sentence each: demand, who is hiring, pay, skills."
    )
    outlook_reason: str = Field(description="One line explaining the given hiring outlook, using the facts.")
    outlook_fact_ids: list[str] = Field(description="Ids of the facts the outlook is based on.")


# ---- checked brief we return ----

class Insight(BaseModel):
    text: str
    fact_ids: list[str]
    confidence: Confidence  # the lowest confidence among the cited facts, set by Python
    based_on: int  # the smallest number of postings (or salaries) among the cited facts
    based_on_kind: Literal["postings", "salaries"] = "postings"


class Recommendations(BaseModel):
    """Calculated by Python from the postings, so they can't be made up."""

    job_title: str  # the most common title among the relevant postings
    salary_band: Optional[str] = None  # middle half of posted pay; None if no posting shows a salary
    lead_skills: list[str] = []  # the most requested skills, for the top of the job description


class FollowupAnswer(BaseModel):
    """LLM structured output: the answer to a question about the last brief."""

    answer: str = Field(description="2-4 sentences for a recruiter. Copy numbers exactly from the facts.")
    fact_ids: list[str] = Field(description="Ids of the facts the answer uses. Empty if none apply.")


class PostingLink(BaseModel):
    title: str
    company: str
    url: str


class MarketBrief(BaseModel):
    role: str
    location: str
    currency: str
    summary: str
    outlook: Optional[Outlook] = None  # None when there is no data to judge
    outlook_reason: str = ""
    recommendations: Optional[Recommendations] = None
    findings: list[Insight] = []
    run_notes: list[str] = []  # questions asked, postings analysed, assumptions: written by Python
    problems: list[str] = []  # technical problems during the run (LLM or API failures), for reviewers
    corrections: list[str] = []  # what Python's checks removed or replaced in the LLM's draft
    facts: list[Fact] = []  # the evidence every finding points to (kept in the JSON, not shown to readers)
    example_postings: list[PostingLink] = []  # kept in the JSON, not shown to readers
    written_by: Literal["llm", "fallback"] = "llm"
