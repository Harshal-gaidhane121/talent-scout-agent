"""Request and response bodies for the API endpoints."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)  # "  hi  " -> "hi"

    session_id: Optional[str] = Field(default=None, examples=[None])
    message: str = Field(min_length=2, max_length=500, examples=["Data Analyst, Bangalore"])


class ChatResponse(BaseModel):
    session_id: str  # send this back with your next message to continue the same run
    # needs_input = agent asked questions, reply = plain answer (no search), completed = search done
    status: Literal["needs_input", "reply", "completed"]
    reply: str  # text to show the user
    questions: list[str] = []  # filled when status is "needs_input"
    result: Optional[dict] = None  # filled when status is "completed"
    tokens_used: int = 0  # LLM tokens this message used (Groq's free tier has a daily limit)
