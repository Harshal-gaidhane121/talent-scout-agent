from app import config
from app.agent.state import ScoutState


def route_after_assess(state: ScoutState) -> str:
    """Decides where to go after assess_request: "ask_user" or "plan_search"."""
    if state["assessment"].is_clear:
        return "plan_search"

    # not clear: ask the user, but only up to MAX_CLARIFY_ROUNDS times
    if state.get("clarify_rounds", 0) < config.MAX_CLARIFY_ROUNDS:
        return "ask_user"

    # asked enough times already, move on with our best guess
    return "plan_search"
