import logging
from typing import Optional

from fastapi import APIRouter, Cookie, HTTPException, Response, status

from app.agent import runner
from app.schemas.api import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Talent Scout"])

SESSION_COOKIE = "session_id"


@router.post("/chat", response_model=ChatResponse)
def chat(
    body: ChatRequest,
    response: Response,
    session_cookie: Optional[str] = Cookie(default=None, alias=SESSION_COOKIE),
):
    """
    Send a message, e.g. "What's the market for a Data Analyst in Bangalore?".
    The conversation is remembered with a browser cookie, so just keep sending messages.
    If the agent asks questions, reply with your answers in the next message.
    """
    # session_id in the body is optional (for programs calling the API); browsers use the cookie
    session_id = body.session_id or session_cookie
    try:
        result = runner.handle_message(session_id, body.message)
    except Exception:
        logger.exception("agent run failed")
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Something went wrong while running the agent")

    response.set_cookie(SESSION_COOKIE, result["session_id"], httponly=True, samesite="lax")
    return result


@router.post("/chat/reset")
def reset_chat(
    response: Response,
    session_cookie: Optional[str] = Cookie(default=None, alias=SESSION_COOKIE),
):
    """Forget the current conversation and start a new one."""
    runner.chat_memory.pop(session_cookie, None)
    response.delete_cookie(SESSION_COOKIE)
    return {"message": "Started a new chat"}
