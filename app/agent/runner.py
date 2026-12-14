"""Runs the agent for one chat message. The API (and later the web page) only calls handle_message().

Built once when the app starts, so its checkpointer keeps paused runs between requests.
If we built a new graph per request, the second message could not find the paused run.
"""

import uuid

from langgraph.types import Command

from app.agent.graph import build_graph
from app.schemas.request import HiringRequest

graph = build_graph()


def thread_config(session_id):
    # session_id is the LangGraph thread_id: it tells the checkpointer which run to load
    return {"configurable": {"thread_id": session_id}}


def is_waiting_for_answer(session_id):
    snapshot = graph.get_state(thread_config(session_id))
    # unknown session (e.g. server restarted) has no saved values -> not waiting
    # paused runs still have a next node to run (ask_user)
    return bool(snapshot.values) and bool(snapshot.next)


def handle_message(session_id, message):
    """One chat turn.

    - no session, unknown session, or the old run already finished -> start a new run
    - session of a paused run -> this message is the answer, resume the run
    """
    if session_id and is_waiting_for_answer(session_id):
        result = graph.invoke(Command(resume=message), thread_config(session_id))
    else:
        session_id = str(uuid.uuid4())
        request = HiringRequest(query=message)
        result = graph.invoke({"request": request}, thread_config(session_id))
    return build_response(session_id, result)


def build_response(session_id, result):
    if result.get("__interrupt__"):
        questions = result["__interrupt__"][0].value["questions"]
        if len(questions) == 1:
            reply = questions[0]
        else:
            reply = "I need a bit more detail:\n" + "\n".join(f"- {q}" for q in questions)
        return {"session_id": session_id, "status": "needs_input", "reply": reply, "questions": questions}

    if result.get("reply"):
        # the run ended without searching (small talk, or too vague)
        return {"session_id": session_id, "status": "reply", "reply": result["reply"]}

    summary = summarise_result(result)
    reply = (
        f"Found {summary['postings_found']} unique postings for "
        f"{summary['role']} in {summary['location']} "
        f"({summary['market_total']} matching jobs on Adzuna)."
    )
    salary = summary["analysis"]["salary"] if summary["analysis"] else None
    if salary:
        reply += (
            f" Median pay {salary['median']:,.0f} {salary['currency']} a year "
            f"(from {salary['postings_with_salary']} postings that show a salary)."
        )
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
        "errors": result.get("errors", []),
    }
