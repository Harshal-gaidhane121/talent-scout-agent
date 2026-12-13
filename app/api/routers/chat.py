import logging

from fastapi import APIRouter, HTTPException, status

from app.agent import runner
from app.schemas.api import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Talent Scout"])


@router.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest):
    """
    Send a hiring request, e.g. "Data Analyst, Bangalore".
    If the agent asks questions (status "needs_input"), answer them by sending
    another message with the same session_id.
    """
    try:
        return runner.handle_message(body.session_id, body.message)
    except runner.SessionNotFound:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            "Session not found. Send your message without a session_id to start a new one.",
        )
    except Exception:
        logger.exception("agent run failed")
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Something went wrong while running the agent")
