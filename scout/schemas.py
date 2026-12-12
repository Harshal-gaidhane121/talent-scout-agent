"""Pydantic models.

Two kinds live here:
1. Data we store in graph state (HiringRequest, ClarificationQA).
2. Schemas the LLM must fill via structured output (RequestAssessment).
   Field descriptions are part of the prompt: the model reads them.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

WorkMode = Literal["remote", "onsite", "hybrid"]


class HiringRequest(BaseModel):
    """What the user asked for, exactly as given (never modified by the LLM)."""

    role: str
    location: str
    seniority: Optional[str] = None
    work_mode: Optional[WorkMode] = None
    currency: Optional[str] = None  # e.g. "INR"; None = use the market's local currency

    def as_text(self) -> str:
        parts = [f"Role: {self.role}", f"Location: {self.location}"]
        if self.seniority:
            parts.append(f"Seniority: {self.seniority}")
        if self.work_mode:
            parts.append(f"Work mode: {self.work_mode}")
        if self.currency:
            parts.append(f"Currency: {self.currency}")
        return "\n".join(parts)


class ClarificationQA(BaseModel):
    """One clarifying question and the user's answer. Goes into the brief's run notes."""

    question: str
    answer: str
    round: int


class RequestAssessment(BaseModel):
    """LLM structured output: is the request specific enough to search for?"""

    is_clear: bool = Field(
        description="True only if the role is a specific occupation AND the location maps to one "
        "searchable place in one supported country."
    )
    ambiguities: list[str] = Field(
        default_factory=list,
        description="What is unclear, e.g. 'Engineer could be software, civil or mechanical'.",
    )
    questions: list[str] = Field(
        default_factory=list,
        description="1-3 short, targeted questions for the user. Empty if is_clear is true.",
    )
    interpreted_role: str = Field(
        description="Best specific job title so far, e.g. 'Software Engineer'."
    )
    interpreted_location: str = Field(
        description="Best searchable location so far, e.g. 'Austin, Texas' or 'Texas'."
    )
    country_code: Optional[str] = Field(
        default=None,
        description="Two-letter lowercase country code of the location, e.g. 'in', 'us', 'gb'. "
        "Null if the country cannot be determined.",
    )
    seniority: Optional[str] = Field(
        default=None, description="junior / mid / senior / lead, if stated or answered."
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Anything you assumed instead of asking, e.g. 'Texas = whole state'.",
    )
