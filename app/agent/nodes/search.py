"""Search step: plan the search, then fetch postings with the search_jobs tool."""

from langchain_core.messages import HumanMessage, SystemMessage

from app import config
from app.agent.nodes.clarify import format_qa
from app.agent.state import ScoutState
from app.prompts import search as prompts
from app.schemas.request import RequestAssessment
from app.schemas.search import SearchPlan
from app.services.llm import get_llm, get_structured_llm
from app.tools.search_jobs import search_jobs
from app.utils.postings import remove_duplicates


# ---------------- plan_search ----------------

def get_planner():
    # separate function so tests can replace it with a fake LLM
    return get_structured_llm(SearchPlan)


def plan_search(state: ScoutState):
    """Record the final interpretation, then ask the LLM for a search plan."""
    a = state["assessment"]
    if a.is_clear:
        assumptions = list(a.assumptions)
    else:
        # we only get here unclear if we already asked the max number of rounds
        note = (
            f"Request still ambiguous after {state.get('clarify_rounds', 0)} rounds; proceeding "
            f"with best interpretation: '{a.interpreted_role}' in '{a.interpreted_location}'."
        )
        assumptions = [note] + a.assumptions

    messages = [
        SystemMessage(prompts.PLAN_SYSTEM),
        HumanMessage(prompts.PLAN_USER.format(
            role=a.interpreted_role,
            location=a.interpreted_location,
            country=a.country_code,
            seniority=a.seniority or "not specified",
            qa=format_qa(state.get("clarifications", [])),
        )),
    ]
    errors = []
    try:
        plan = get_planner().invoke(messages)
    except Exception as e:
        # LLM failed: a simple plan with just the role itself still works
        plan = SearchPlan(title_variants=[a.interpreted_role], location=a.interpreted_location)
        errors.append(f"plan_search: LLM failed ({type(e).__name__}), searched the role title only")

    update = {"search_plan": check_plan(plan, a), "assumptions": assumptions}
    if errors:
        update["errors"] = errors
    return update


def check_plan(plan: SearchPlan, a: RequestAssessment):
    """Our own checks on the plan the LLM made."""
    # remove empty / repeated titles, keep at most 3
    titles = []
    for t in plan.title_variants:
        t = t.strip()
        if t and t.lower() not in [x.lower() for x in titles]:
            titles.append(t)
    if not titles:
        titles = [a.interpreted_role]
    titles = titles[: config.MAX_TITLE_VARIANTS]

    days = plan.max_days_old
    if days < 7 or days > 90:
        days = config.DEFAULT_MAX_DAYS_OLD

    return plan.model_copy(update={
        "title_variants": titles,
        "country_code": a.country_code,  # always from the assessment, never changed by the planner
        "max_days_old": days,
        "target_postings": min(max(plan.target_postings, 20), 200),
    })


# ---------------- fetch_postings (tool calling) ----------------

def get_fetch_llm():
    # the LLM with our search_jobs tool attached, so it can ask us to call it
    return get_llm(config.PRIMARY_MODEL).bind_tools([search_jobs])


def run_one_search(call, plan: SearchPlan):
    # country and date range always come from the plan, whatever the LLM wrote
    call["args"]["country_code"] = plan.country_code
    call["args"]["max_days_old"] = plan.max_days_old
    call["args"].setdefault("location", plan.location)
    return search_jobs.invoke(call)  # runs our Python function, returns a ToolMessage


def run_searches(plan: SearchPlan):
    """Tool-calling loop.

    The LLM asks for a search -> we run it -> we show it the short result ->
    it asks for the next search or says DONE. At most MAX_TITLE_VARIANTS searches.
    Returns (tool_messages, notes).
    """
    messages = [
        SystemMessage(prompts.FETCH_SYSTEM.format(max_calls=config.MAX_TITLE_VARIANTS)),
        HumanMessage(prompts.FETCH_USER.format(plan=plan.model_dump_json(indent=1))),
    ]
    llm = get_fetch_llm()
    results = []
    notes = []

    while len(results) < config.MAX_TITLE_VARIANTS:
        try:
            ai_message = llm.invoke(messages)
        except Exception as e:
            notes.append(f"fetch_postings: LLM failed ({type(e).__name__})")
            break
        calls = [c for c in ai_message.tool_calls if c["name"] == "search_jobs"]
        if not calls:
            break  # the model decided it is done
        messages.append(ai_message)
        for call in calls:
            if len(results) >= config.MAX_TITLE_VARIANTS:
                break
            tool_message = run_one_search(call, plan)
            results.append(tool_message)
            messages.append(tool_message)  # the model sees only the short text, not the postings

    if not results:
        # the model made no searches at all, so we search each planned title ourselves
        for i, title in enumerate(plan.title_variants):
            call = {"name": "search_jobs", "args": {"title": title}, "id": f"fallback-{i}", "type": "tool_call"}
            results.append(run_one_search(call, plan))
        notes.append("LLM made no tool calls; searched each planned title directly")

    return results, notes


def fetch_postings(state: ScoutState):
    plan = state["search_plan"]
    attempt = state.get("fetch_attempts", 0) + 1
    old_postings = state.get("postings", [])

    if not plan.country_code:
        return {
            "fetch_attempts": attempt,
            "postings": old_postings,
            "errors": ["fetch_postings: no supported country, so no search was made"],
        }

    tool_messages, notes = run_searches(plan)
    new_postings = []
    log = []
    errors = list(notes)
    total = state.get("market_total", 0)

    for tool_message in tool_messages:
        result = tool_message.artifact
        log.append(f"attempt {attempt}: {tool_message.content}")
        new_postings.extend(result["postings"])
        total = max(total, result["total_count"])  # max, not sum: the searches overlap
        if result["error"]:
            errors.append(result["error"])

    all_postings = remove_duplicates(old_postings + new_postings)
    log.append(
        f"attempt {attempt}: {len(new_postings)} fetched, "
        f"{len(all_postings)} unique postings after removing duplicates"
    )

    update = {
        "postings": all_postings,
        "market_total": total,
        "fetch_attempts": attempt,
        "fetch_log": log,
    }
    if errors:
        update["errors"] = errors
    return update
