from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from scout import config, prompts
from scout.llm import get_llm, get_structured_llm
from scout.postings import remove_duplicates
from scout.schemas import ClarificationQA, RequestAssessment, SearchPlan
from scout.state import ScoutState
from scout.tools import search_jobs


# ---------------- intake ----------------

def intake(state: ScoutState):
    """Clean up the request text and start the round counter. No LLM needed here."""
    req = state["request"]
    cleaned = req.model_copy(update={
        "role": " ".join(req.role.split()),          # removes extra spaces
        "location": " ".join(req.location.split()),
        "currency": req.currency.upper() if req.currency else None,
    })
    return {"request": cleaned, "clarify_rounds": 0}


# ---------------- assess_request ----------------

def get_assessor():
    # kept as a separate function so tests can replace it with a fake LLM
    return get_structured_llm(RequestAssessment)


def format_qa(clarifications):
    if not clarifications:
        return "(none yet)"
    lines = []
    for qa in clarifications:
        lines.append(f"Q{qa.round}: {qa.question}\nA: {qa.answer}")
    return "\n".join(lines)


def assess_request(state: ScoutState):
    """Ask the LLM whether the request is clear enough to search, and what to ask if not."""
    req = state["request"]
    countries = ", ".join(config.ADZUNA_COUNTRIES)
    messages = [
        SystemMessage(prompts.ASSESS_SYSTEM.format(countries=countries)),
        HumanMessage(prompts.ASSESS_USER.format(
            request=req.as_text(),
            qa=format_qa(state.get("clarifications", [])),
        )),
    ]

    try:
        result = get_assessor().invoke(messages)
    except Exception as e:
        # LLM failed even after retries and the backup model.
        # Don't crash: continue with the request as typed and note it.
        fallback = RequestAssessment(
            is_clear=True,
            interpreted_role=req.role,
            interpreted_location=req.location,
        )
        return {
            "assessment": fallback,
            "errors": [f"assess_request: LLM failed ({type(e).__name__}), used request as typed"],
            "assumptions": ["Request used exactly as typed because the LLM was unavailable."],
        }

    return {"assessment": check_assessment(result)}


def check_assessment(a: RequestAssessment):
    """Our own checks on the LLM output, because we can't trust it 100%."""
    questions = [q.strip() for q in a.questions if q and q.strip()]
    questions = questions[:3]  # spec says 1-3 questions
    is_clear = a.is_clear

    # Adzuna only covers some countries. If the country isn't one of them, we must ask.
    country = (a.country_code or "").lower().strip()
    if country not in config.ADZUNA_COUNTRIES:
        is_clear = False
        country = None
        already_asked = any("country" in q.lower() for q in questions)
        if not already_asked:
            supported = ", ".join(c.upper() for c in config.ADZUNA_COUNTRIES)
            questions = questions[:2] + [f"Which country should we search? Supported: {supported}."]

    if is_clear:
        questions = []  # a clear request should never pause
    elif not questions:
        # model said unclear but gave no question, so ask a general one
        questions = ["Could you give the exact job title and the city (or say 'whole country')?"]

    return a.model_copy(update={"is_clear": is_clear, "questions": questions, "country_code": country})


# ---------------- ask_user (human in the loop) ----------------

def ask_user(state: ScoutState):
    """Pause the graph and wait for the user's answers.

    Note: when we resume, LangGraph runs this node again from the first line,
    and this time interrupt() returns the answers. So we must not call the LLM
    or any API before interrupt(), otherwise it would run twice.
    """
    questions = state["assessment"].questions
    round_no = state.get("clarify_rounds", 0) + 1

    answers = interrupt({"type": "clarification", "round": round_no, "questions": questions})

    return {
        "clarifications": pair_answers(questions, answers, round_no),
        "clarify_rounds": round_no,
    }


def pair_answers(questions, answers, round_no):
    """Match each question with its answer. Answers come as a list (one per question).
    If we get a single string, it's treated as the answer to the first question."""
    if isinstance(answers, str):
        answers = [answers]
    qa_list = []
    for i, question in enumerate(questions):
        answer = str(answers[i]).strip() if i < len(answers) and answers[i] else ""
        qa_list.append(ClarificationQA(question=question, answer=answer or "(no answer)", round=round_no))
    return qa_list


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
