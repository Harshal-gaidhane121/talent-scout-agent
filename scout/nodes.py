from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from scout import config, prompts
from scout.llm import get_structured_llm
from scout.schemas import ClarificationQA, RequestAssessment
from scout.state import ScoutState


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

def plan_search(state: ScoutState):
    """For now: record the final interpretation. Search planning will be added here next."""
    a = state["assessment"]
    if a.is_clear:
        return {"assumptions": a.assumptions}

    # we only get here unclear if we already asked the max number of rounds
    note = (
        f"Request still ambiguous after {state.get('clarify_rounds', 0)} rounds; proceeding "
        f"with best interpretation: '{a.interpreted_role}' in '{a.interpreted_location}'."
    )
    return {"assumptions": [note] + a.assumptions}
