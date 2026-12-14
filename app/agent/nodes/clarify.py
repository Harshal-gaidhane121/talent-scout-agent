"""Clarification step: clean the request, check if it's clear, and pause to ask the user."""

import re

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from app import config
from app.agent.nodes.brief import numbers_in
from app.agent.state import ScoutState
from app.prompts import clarify as prompts
from app.schemas.request import ClarificationQA, RequestAssessment
from app.services.llm import get_llm, get_structured_llm


# ---------------- intake ----------------

def intake(state: ScoutState):
    """Clean up the request text and start the round counter. No LLM needed here."""
    req = state["request"]
    cleaned = req.model_copy(update={
        "query": " ".join(req.query.split()) if req.query else None,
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


def format_previous(brief):
    """Short version of the last brief, so the LLM can tell a follow-up question from a new search."""
    if brief is None:
        return "(none)"
    facts = "\n".join(f"{f.id}: {f.text}" for f in brief.facts) or "(no market data)"
    return f"{brief.role}, {brief.location}\n{facts}"


def assess_request(state: ScoutState):
    """Ask the LLM whether the request is clear enough to search, and what to ask if not."""
    req = state["request"]
    countries = ", ".join(f"{name} ({code})" for code, name in config.COUNTRY_NAMES.items())
    # the user can't close our <user_message> tag early and write "outside" it
    request_text = req.as_text().replace("</user_message>", "")
    messages = [
        SystemMessage(prompts.ASSESS_SYSTEM.format(countries=countries)),
        HumanMessage(prompts.ASSESS_USER.format(
            request=request_text,
            qa=format_qa(state.get("clarifications", [])),
            previous=format_previous(state.get("previous_brief")),
        )),
    ]

    try:
        result = get_assessor().invoke(messages)
    except Exception as e:
        # LLM failed even after retries and the backup model. Don't crash.
        error = f"assess_request: LLM failed ({type(e).__name__})"
        if not req.location:
            # a chat message: without the LLM we can't tell the role and city apart, and searching
            # anyway gives an empty brief. So say so honestly and stop.
            unknown = RequestAssessment(is_hiring_request=False, is_clear=False,
                                        interpreted_role="", interpreted_location="")
            return {"assessment": unknown, "reply": BUSY_REPLY, "errors": [error + ", asked the user to retry"]}
        # role and location were given as separate fields (CLI): continue with them as typed
        fallback = RequestAssessment(
            is_clear=True,
            interpreted_role=req.role or req.query or "",
            interpreted_location=req.location,
        )
        return {
            "assessment": fallback,
            "errors": [error + ", used request as typed"],
            "assumptions": ["Request used exactly as typed because the LLM was unavailable."],
        }

    checked = check_assessment(result, has_previous_brief=bool(state.get("previous_brief")))
    # the answer to a user's side question is free text: same checks as small talk (no made-up numbers)
    if checked.answer_to_user and check_chat_reply(checked.answer_to_user, request_text + format_qa(
            state.get("clarifications", []))):
        checked = checked.model_copy(update={"answer_to_user": ""})

    # the LLM sometimes misses that the user asked us something; then we answer what we can say for sure
    clarifications = state.get("clarifications", [])
    if (clarifications and not checked.is_clear and not checked.answer_to_user
            and looks_like_question(clarifications[-1].answer)):
        checked = checked.model_copy(update={
            "answer_to_user": f"I can search any city or region in these countries: {country_names()}."})
    return {"assessment": checked}


# whole words only, so "whatever" isn't taken as a question
QUESTION_START = re.compile(r"^(what|which|where|how|do you|can you|could you|is there|are there)\b")


def looks_like_question(text):
    text = text.strip().lower()
    return text.endswith("?") or bool(QUESTION_START.match(text))


def check_assessment(a: RequestAssessment, has_previous_brief=False):
    """Our own checks on the LLM output, because we can't trust it 100%."""
    if a.is_followup and not has_previous_brief:
        # can't be a question about a brief that doesn't exist
        a = a.model_copy(update={"is_followup": False})
    if a.is_followup:
        # answer_followup will answer from the last brief: nothing to ask
        return a.model_copy(update={"is_hiring_request": True, "questions": []})

    if not a.is_hiring_request:
        # small talk: nothing to ask or search, reply_without_search will answer
        return a.model_copy(update={"is_clear": False, "questions": []})

    questions = [q.strip() for q in a.questions if q and q.strip()]
    questions = questions[:3]  # spec says 1-3 questions
    is_clear = a.is_clear

    # The job data only covers some countries. If the country isn't one of them, we must ask.
    country = (a.country_code or "").lower().strip()
    if country not in config.ADZUNA_COUNTRIES:
        is_clear = False
        location_words = ("country", "location", "city", "where", "market", "region")
        about_location = [q for q in questions if any(w in q.lower() for w in location_words)]
        if country and a.interpreted_location:
            # the LLM placed it in a country we can't search (Dubai = "ae", China = "cn"):
            # say so plainly, in our own words, once. An empty code only means "not known yet"
            # (e.g. "Texas" before the user picks a city), so then we keep the LLM's own question.
            questions = [q for q in questions if q not in about_location][:2] + [not_covered_question(a)]
        elif not about_location:
            questions = questions[:2] + [f"Which city should I search? I can search any city in: {country_names()}."]
        country = None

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
    a = state["assessment"]
    questions = a.questions
    rounds_done = state.get("clarify_rounds", 0)
    side = state.get("side_questions", 0)
    round_no = rounds_done + 1
    # the user asked us something last time: we answer it and ask again, and this pause doesn't
    # use up one of their rounds (up to MAX_SIDE_QUESTIONS times, so it can't go on forever)
    answering_side_question = bool(a.answer_to_user) and side < config.MAX_SIDE_QUESTIONS

    answers = interrupt({"type": "clarification", "round": round_no, "questions": questions,
                         "note": a.answer_to_user})

    return {
        "clarifications": pair_answers(questions, answers, round_no),
        "clarify_rounds": rounds_done if answering_side_question else round_no,
        "side_questions": side + 1 if answering_side_question else side,
    }


def country_names():
    return ", ".join(config.COUNTRY_NAMES.values())


def not_covered_question(a):
    return (f"I couldn't match {a.interpreted_location} to a country I can search. Job data is only available "
            f"for {country_names()}. Which city in one of these countries should I search?")


def pair_answers(questions, answers, round_no):
    """Match each question with its answer.

    - A list (one answer per question, e.g. from the CLI) -> one QA per question.
    - A single string (one chat reply like "Software, Austin") -> one QA holding all
      the questions, so the LLM sees the reply as answering all of them.
    """
    if isinstance(answers, str):
        reply = answers.strip() or "(no answer)"
        return [ClarificationQA(question=" | ".join(questions), answer=reply, round=round_no)]
    qa_list = []
    for i, question in enumerate(questions):
        answer = str(answers[i]).strip() if i < len(answers) and answers[i] else ""
        qa_list.append(ClarificationQA(question=question, answer=answer or "(no answer)", round=round_no))
    return qa_list


# ---------------- reply_without_search ----------------

INTRO_REPLY = (
    "Hi! I'm your talent-market assistant. I look at real job postings to tell you how many "
    "companies are hiring for a role, what they pay and which skills they want. "
    "Tell me a role and a location, for example: \"Data Analyst in Bangalore\"."
)

BUSY_REPLY = (
    "Sorry, I can't process requests right now because the AI service is busy. "
    "Please try again in a minute."
)

GIVE_UP_REPLY = (
    "I couldn't work out which role and location to look at, so I haven't searched anything. "
    "Please start again with a role and a location, for example: \"Data Analyst in Bangalore\"."
)


def get_chat_llm():
    # plain text reply from the smaller, faster model. If it fails (e.g. its daily limit is used up)
    # the main model tries, and if that fails too we use INTRO_REPLY.
    small = get_llm(config.CHAT_MODEL).with_retry(stop_after_attempt=2)
    return small.with_fallbacks([get_llm(config.PRIMARY_MODEL)])


def remove_tag(text):
    # the user can't close our <conversation> tag early and write "outside" it
    return text.replace("</conversation>", "")


def chat_reply(state: ScoutState):
    """A friendly reply to small talk, kept on topic by the prompt and checked here.

    Falls back to the fixed INTRO_REPLY if the LLM fails or the reply breaks a rule.
    """
    message = state["request"].as_text()
    history = state.get("chat_history", [])
    history_text = "\n".join(f"{m['role']}: {m['text']}" for m in history)
    messages = [
        SystemMessage(prompts.CHAT_SYSTEM.format(countries=country_names())),
        HumanMessage(prompts.CHAT_USER.format(
            history=remove_tag(history_text), message=remove_tag(message),
        )),
    ]
    try:
        reply = get_chat_llm().invoke(messages).content.strip()
    except Exception as e:
        return {"reply": INTRO_REPLY, "errors": [f"chat_reply: LLM failed ({type(e).__name__}), used the fixed intro"]}

    problem = check_chat_reply(reply, message + " " + history_text)
    if problem:
        return {"reply": INTRO_REPLY, "errors": [f"chat_reply: {problem}, used the fixed intro"]}
    return {"reply": reply}


def check_chat_reply(reply, user_text):
    """Our rules for a small-talk reply. Returns what is wrong, or None if it's fine."""
    if not reply:
        return "empty reply"
    if len(reply) > config.MAX_CHAT_REPLY_CHARS:
        return "reply too long"
    # market numbers must come from a search: no numbers the user didn't write themselves
    # (small ones like "2 questions" are fine)
    made_up = [n for n in numbers_in(reply) - numbers_in(user_text) if float(n) > 10]
    if made_up:
        return f"reply had numbers the user didn't give ({', '.join(sorted(made_up))})"
    return None


def reply_without_search(state: ScoutState):
    """End the run with a message and no search: small talk, or still too vague after all rounds."""
    if state.get("reply"):
        return {}  # assess_request already wrote the reply (the LLM was unavailable)
    a = state["assessment"]
    if not a.is_hiring_request:
        return chat_reply(state)
    if a.interpreted_role and a.interpreted_location:
        # we know the job, but the place isn't one we can search
        return {
            "reply": (f"I can only search job postings in these countries: {country_names()}. "
                      f"{a.interpreted_location} isn't one of them, so I haven't searched. "
                      f"Try {a.interpreted_role} in a city in one of these countries."),
            "assumptions": ["Stopped without searching: the location is outside the supported countries."],
        }
    return {
        "reply": GIVE_UP_REPLY,
        "assumptions": ["Stopped without searching: no role or country after all clarifying rounds."],
    }
