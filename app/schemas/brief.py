"""Schemas for the final market brief.

Fact       a number Python calculated, with an id (F1, F2...) and the postings it comes from
BriefDraft what the LLM writes (structured output); every insight must cite fact ids
MarketBrief the checked brief we return: confidence copied from the facts by Python
"""

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.analysis import Confidence


class Fact(BaseModel):
    id: str  # "F1"
    topic: Literal["demand", "pay", "skills"]
    text: str  # e.g. "SQL is asked for in 16 of 48 postings (33.3%)."
    confidence: Confidence
    posting_ids: list[str] = []  # evidence


# ---- LLM structured output ----

class DraftInsight(BaseModel):
    text: str = Field(description="One or two sentences for a recruiter. Copy numbers exactly from the facts.")
    fact_ids: list[str] = Field(description="Ids of the facts this insight is based on, e.g. ['F1', 'F3'].")


class BriefDraft(BaseModel):
    summary: str = Field(description="2-3 sentences: the most important things a recruiter should know.")
    demand: list[DraftInsight] = Field(description="1-3 insights on how many jobs are open and who is hiring.")
    pay: list[DraftInsight] = Field(description="1-3 insights on pay. Empty list if there are no pay facts.")
    skills: list[DraftInsight] = Field(description="1-3 insights on the skills employers ask for.")
    outlook: list[DraftInsight] = Field(
        description="1-3 insights on what this means for the recruiter: how hard the role is to fill, "
        "how competitive the offer should be."
    )


# ---- checked brief we return ----

class Insight(BaseModel):
    text: str
    fact_ids: list[str]
    confidence: Confidence  # the lowest confidence among the cited facts, set by Python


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
    demand: list[Insight] = []
    pay: list[Insight] = []
    skills: list[Insight] = []
    outlook: list[Insight] = []
    facts: list[Fact] = []  # the evidence every insight points to
    example_postings: list[PostingLink] = []
    run_notes: list[str] = []  # assumptions, widening, errors: written by Python, not the LLM
    written_by: Literal["llm", "fallback"] = "llm"
