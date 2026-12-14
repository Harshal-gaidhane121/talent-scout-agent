"""Runs the agent for one chat message. The API (and later the web page) only calls handle_message().

Built once when the app starts, so its checkpointer keeps paused runs between requests.
If we built a new graph per request, the second message could not find the paused run.
"""

import uuid

from langgraph.types import Command

from app import config
from app.agent.graph import build_graph
from app.schemas.request import HiringRequest
from app.utils.render import to_markdown
from app.utils.run_log import RunLogger
from app.utils.tokens import TokenCounter

graph = build_graph()

# last few messages of each chat, by session id. Kept in memory like the paused runs,
# so it is lost when the server restarts.
chat_memory = {}


def thread_config(session_id):
    # session_id is the LangGraph thread_id: it tells the checkpointer which run to load
    return {"configurable": {"thread_id": session_id}}


def is_waiting_for_answer(session_id):
    snapshot = graph.get_state(thread_config(session_id))
    # unknown session (e.g. server restarted) has no saved values -> not waiting
    # paused runs still have a next node to run (ask_user)
    return bool(snapshot.values) and bool(snapshot.next)


def last_brief(session_id):
    """The newest brief from this chat's previous run, so a follow-up question can use it.

    A run that only answered a follow-up has no brief of its own, but it still carries the one it
    answered from (previous_brief), so the user can ask several follow-ups in a row.
    """
    if not session_id:
        return None
    values = graph.get_state(thread_config(session_id)).values
    return values.get("brief") or values.get("previous_brief")


def handle_message(session_id, message):
    """One chat turn.

    - no session, unknown session, or the old run already finished -> start a new run
      (it gets the last brief of this chat, in case the message is a follow-up question)
    - session of a paused run -> this message is the answer, resume the run
    """
    resuming = bool(session_id) and is_waiting_for_answer(session_id)
    previous = None
    if resuming:
        history = chat_memory.get(session_id, [])
    else:
        previous = last_brief(session_id)
        # a new run gets a new session id, so move this chat's memory to it
        history = chat_memory.pop(session_id, []) if session_id else []
        session_id = str(uuid.uuid4())

    run_config = thread_config(session_id)
    # callbacks are handed down to every node, LLM call and tool call of this run
    tokens = TokenCounter()
    run_config["callbacks"] = [tokens]
    logger = None
    if config.SAVE_RUN_LOGS:
        logger = RunLogger(session_id)
        run_config["callbacks"].append(logger)
        logger.user_message(message, resuming)

    if resuming:
        result = graph.invoke(Command(resume=message), run_config)
    else:
        start = {"request": HiringRequest(query=message)}
        if previous:
            start["previous_brief"] = previous
        if history:
            start["chat_history"] = history
        result = graph.invoke(start, run_config)

    response = build_response(session_id, result)
    response["tokens_used"] = tokens.total
    chat_memory[session_id] = remember(history, message, response)
    if logger:
        logger.finished(response["status"], response["reply"], tokens.summary())
    return response


def remember(history, message, response):
    """Add this turn to the chat memory and keep only the last few messages."""
    if response["status"] == "completed":
        r = response["result"]
        agent_text = f"(wrote a market brief for {r['role']} in {r['location']})"
    else:
        agent_text = response["reply"][:500]
    history = history + [{"role": "user", "text": message}, {"role": "agent", "text": agent_text}]
    return history[-config.CHAT_MEMORY_MESSAGES:]


def build_response(session_id, result):
    if result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        questions = payload["questions"]
        if len(questions) == 1:
            reply = questions[0]
        else:
            reply = "I need a bit more detail:\n" + "\n".join(f"- {q}" for q in questions)
        if payload.get("note"):
            # the user asked us something: answer first, then ask again
            reply = payload["note"] + "\n\n" + reply
        return {"session_id": session_id, "status": "needs_input", "reply": reply, "questions": questions}

    if result.get("reply"):
        # the run ended without searching (small talk, or too vague)
        return {"session_id": session_id, "status": "reply", "reply": result["reply"]}

    summary = summarise_result(result)
    reply = to_markdown(result["brief"])  # the market brief is the answer
    return {"session_id": session_id, "status": "completed", "reply": reply, "result": summary}


def summarise_result(result):
    """What we return for now. The market brief will replace most of this later."""
    a = result.get("assessment")
    plan = result.get("search_plan")
    postings = result.get("postings", [])
    return {
        "role": a.interpreted_role if a else "",
        "location": a.interpreted_location if a else "",
        "country_code": a.country_code if a else None,
        "seniority": a.seniority if a else None,
        "work_mode": a.work_mode if a else None,
        "currency": a.currency if a else None,
        "clarifications": [qa.model_dump() for qa in result.get("clarifications", [])],
        "search_plan": plan.model_dump() if plan else None,
        "market_total": result.get("market_total", 0),
        "fetch_attempts": result.get("fetch_attempts", 0),  # 1 = no widening needed
        "postings_found": len(postings),
        "sample_postings": [
            {"title": p.title, "company": p.company, "location": p.location, "url": p.url}
            for p in postings[:5]
        ],
        "fetch_log": result.get("fetch_log", []),
        "assumptions": result.get("assumptions", []),
        "analysis": result["analysis"].model_dump() if result.get("analysis") else None,
        "brief": result["brief"].model_dump(),
        "errors": result.get("errors", []),
    }
