"""Follow-up step: answer a question about the last brief from its facts, without a new search.

The same check as the brief applies: the answer can only use numbers that are in the brief's facts.
"""

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.nodes.brief import numbers_in, unknown_numbers
from app.agent.state import ScoutState
from app.prompts import followup as prompts
from app.schemas.brief import FollowupAnswer
from app.services.llm import get_structured_llm

CONFIDENCE_ORDER = ["low", "medium", "high"]


def get_answerer():
    return get_structured_llm(FollowupAnswer)


def answer_followup(state: ScoutState):
    brief = state["previous_brief"]
    question = state["request"].as_text().replace("</question>", "")
    header = f"**About your last brief ({brief.role}, {brief.location}):**\n\n"

    if not brief.facts:
        return {"reply": header + "That brief had no market data, so there is nothing to answer from. "
                "Try a new search with a role and a city, for example \"Data Analyst in Bangalore\"."}

    facts_text = "\n".join(f"{f.id} [confidence {f.confidence}]: {f.text}" for f in brief.facts)
    messages = [
        SystemMessage(prompts.FOLLOWUP_SYSTEM),
        HumanMessage(prompts.FOLLOWUP_USER.format(
            role=brief.role, location=brief.location, facts=facts_text, question=question,
        )),
    ]
    try:
        result = get_answerer().invoke(messages)
    except Exception as e:
        return {
            "reply": header + "I couldn't answer that just now. Please try again in a moment.",
            "errors": [f"answer_followup: LLM failed ({type(e).__name__})"],
        }

    facts_by_id = {f.id: f for f in brief.facts}
    cited = [facts_by_id[i] for i in result.fact_ids if i in facts_by_id]

    # same rule as the brief: every number must come from the brief's facts
    bad = unknown_numbers(result.answer, brief.facts)
    if bad:
        return {
            "reply": header + "I can't answer that reliably using only the numbers in the last brief. "
            "Try asking about its pay, skills or demand, or run a new search.",
            "errors": [f"answer_followup: dropped an answer with numbers not in its evidence ({', '.join(bad)})"],
        }

    # the model sometimes forgets to list its facts: then add the facts whose numbers the answer
    # uses. Small numbers like "4 years" are skipped, they would match unrelated facts.
    if not cited:
        used = {n for n in numbers_in(result.answer) if float(n) > 10}
        cited = [f for f in brief.facts if used & numbers_in(f.text)]

    reply = header + result.answer.strip()
    if cited:
        lowest = min((f.confidence for f in cited), key=CONFIDENCE_ORDER.index)
        reply += f"\n\n_[{lowest} confidence; evidence: {', '.join(f.id for f in cited)}]_"
    return {"reply": reply}
