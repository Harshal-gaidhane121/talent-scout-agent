from langgraph.types import Send

from app import config
from app.agent.state import ScoutState


def route_after_assess(state: ScoutState) -> str:
    """Decides where to go after assess_request.

    "answer_followup"      -> a question about the last brief in this chat, answered from it
    "reply_without_search" -> small talk, or too vague to search even after all rounds
    "ask_user"             -> hiring request but unclear, we still have rounds left
    "plan_search"          -> clear, or out of rounds but we know at least role + country
    """
    a = state["assessment"]

    if a.is_followup and state.get("previous_brief"):
        return "answer_followup"

    if not a.is_hiring_request:
        return "reply_without_search"

    if a.is_clear:
        return "plan_search"

    # not clear: ask the user, but only up to MAX_CLARIFY_ROUNDS times
    if state.get("clarify_rounds", 0) < config.MAX_CLARIFY_ROUNDS:
        return "ask_user"
    # the user asked us something instead of answering: answer and ask once more (doesn't use a round)
    if a.answer_to_user and state.get("side_questions", 0) < config.MAX_SIDE_QUESTIONS:
        return "ask_user"

    # asked enough times already: move on with our best guess,
    # but only if we at least know what to search for and where
    if a.interpreted_role and a.country_code:
        return "plan_search"
    return "reply_without_search"


def route_after_fetch(state: ScoutState) -> str:
    """Decision 2: do we have enough relevant postings, or do we widen the search?

    "enough"         -> enough postings, or retries used up (continue with what we have)
    "broaden_search" -> too few postings and we still have retries left
    """
    if not state["search_plan"].country_code:
        return "enough"  # nothing was searched (no supported country), widening won't help

    if len(state.get("postings", [])) >= config.MIN_RELEVANT_POSTINGS:
        return "enough"

    # fetch has run fetch_attempts times; the first run is not a retry
    retries_done = state.get("fetch_attempts", 1) - 1
    if retries_done < config.MAX_BROADEN_RETRIES:
        return "broaden_search"
    return "enough"


def after_fetch(state: ScoutState):
    """What runs after fetch_postings.

    Too few postings -> broaden_search.
    Otherwise -> split the postings into batches and send each batch to its own
    extract_skills run. LangGraph runs them in parallel and waits for all of them.
    No postings at all -> straight to compute_stats (nothing to read).
    """
    if route_after_fetch(state) == "broaden_search":
        return "broaden_search"

    postings = state.get("postings", [])
    if not postings:
        return "compute_stats"

    role = state["search_plan"].title_variants[0]
    size = config.SKILL_BATCH_SIZE
    batches = [postings[i:i + size] for i in range(0, len(postings), size)]
    return [Send("extract_skills", {"skill_batch": batch, "skill_role": role}) for batch in batches]
