"""Schemas for the hiring request and the clarification step.

Field descriptions also act as instructions for the LLM when it fills RequestAssessment.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

WorkMode = Literal["remote", "onsite", "hybrid"]


class HiringRequest(BaseModel):
    """What the user asked for, exactly as given (never modified by the LLM).

    The user can type a free-text query ("senior React developer in Pune, remote")
    or fill the fields directly. The LLM turns either into clean fields in RequestAssessment.
    """

    query: Optional[str] = None  # free text from the chat box
    role: str = ""
    location: str = ""
    seniority: Optional[str] = None
    work_mode: Optional[WorkMode] = None
    currency: Optional[str] = None  # e.g. "INR"; None = use the market's local currency

    def as_text(self) -> str:
        parts = []
        if self.query:
            parts.append(f"Request: {self.query}")
        if self.role:
            parts.append(f"Role: {self.role}")
        if self.location:
            parts.append(f"Location: {self.location}")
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

    is_hiring_request: bool = Field(
        default=True,
        description="False if the conversation is not about hiring at all (greeting, small talk, "
        "off-topic). Once the user has asked about a role, it stays true.",
    )
    is_followup: bool = Field(
        default=False,
        description="True if the message is a question about the previous brief in this chat that can be "
        "answered from that brief, with no new search. False if there is no previous brief.",
    )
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
        description="Best specific job title so far, e.g. 'Software Engineer'. "
        "Empty string if the user hasn't said any role yet."
    )
    interpreted_location: str = Field(
        description="Best searchable location so far, e.g. 'Austin, Texas' or 'Texas'."
    )
    country_code: Optional[str] = Field(
        default=None,
        description="Two-letter lowercase country code of the location, e.g. 'in', 'us', 'gb'. Fill it even "
        "if the country is not supported, e.g. 'cn' for China, 'hk' for Hong Kong, 'ae' for Dubai. "
        "Null only if there is no location yet.",
    )
    seniority: Optional[str] = Field(
        default=None, description="junior / mid / senior / lead, if stated or answered."
    )
    work_mode: Optional[WorkMode] = Field(
        default=None, description="remote / onsite / hybrid, only if stated or answered."
    )
    currency: Optional[str] = Field(
        default=None, description="Three-letter currency code (e.g. 'INR', 'USD'), only if the user asked for one."
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Anything you assumed instead of asking, e.g. 'Texas = whole state', "
        "or a spelling you fixed, e.g. 'Read \"data analysis\" as Data Analyst'.",
    )
    answer_to_user: str = Field(
        default="",
        description="If the user's latest message asks you something instead of answering (e.g. which "
        "countries or cities you can search), a short, true answer in 1-2 sentences. Otherwise empty.",
    )
