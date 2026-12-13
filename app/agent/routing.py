from app import config
from app.agent.state import ScoutState


def route_after_assess(state: ScoutState) -> str:
    """Decides where to go after assess_request.

    "reply_without_search" -> small talk, or too vague to search even after all rounds
    "ask_user"             -> hiring request but unclear, we still have rounds left
    "plan_search"          -> clear, or out of rounds but we know at least role + country
    """
    a = state["assessment"]

    if not a.is_hiring_request:
        return "reply_without_search"

    if a.is_clear:
        return "plan_search"

    # not clear: ask the user, but only up to MAX_CLARIFY_ROUNDS times
    if state.get("clarify_rounds", 0) < config.MAX_CLARIFY_ROUNDS:
        return "ask_user"

    # asked enough times already: move on with our best guess,
    # but only if we at least know what to search for and where
    if a.interpreted_role and a.country_code:
        return "plan_search"
    return "reply_without_search"
