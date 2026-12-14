"""Graph wiring. Read this file to see the whole agent at a glance."""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from app.agent.nodes import analyse, brief, clarify, followup, search
from app.agent.routing import after_fetch, route_after_assess
from app.agent.state import ScoutState


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)

    g.add_node("intake", clarify.intake)
    g.add_node("assess_request", clarify.assess_request)
    g.add_node("ask_user", clarify.ask_user)
    g.add_node("reply_without_search", clarify.reply_without_search)
    g.add_node("answer_followup", followup.answer_followup)
    g.add_node("plan_search", search.plan_search)
    g.add_node("fetch_postings", search.fetch_postings)
    g.add_node("broaden_search", search.broaden_search)
    g.add_node("extract_skills", analyse.extract_skills)
    g.add_node("compute_stats", analyse.compute_stats)
    g.add_node("write_brief", brief.write_brief)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_request")
    # Decision 1: question about the last brief -> answer it, small talk -> reply,
    # unclear -> pause and ask, clear -> plan
    g.add_conditional_edges(
        "assess_request", route_after_assess,
        ["answer_followup", "reply_without_search", "ask_user", "plan_search"],
    )
    # After the user answers, re-assess with the answers in state
    g.add_edge("ask_user", "assess_request")
    g.add_edge("reply_without_search", END)
    g.add_edge("answer_followup", END)
    g.add_edge("plan_search", "fetch_postings")
    # Decision 2: too few postings -> widen and fetch again (max 2 retries),
    # enough -> read skills from all batches in parallel (Send API)
    g.add_conditional_edges(
        "fetch_postings", after_fetch, ["broaden_search", "extract_skills", "compute_stats"]
    )
    g.add_edge("broaden_search", "fetch_postings")
    # compute_stats waits until every extract_skills batch has finished
    g.add_edge("extract_skills", "compute_stats")
    g.add_edge("compute_stats", "write_brief")
    g.add_edge("write_brief", END)

    # The checkpointer saves state after every node under a thread_id.
    # Without it, interrupt() cannot work: there'd be nothing to resume from.
    if checkpointer is None:
        checkpointer = InMemorySaver(serde=make_serializer())
    return g.compile(checkpointer=checkpointer)


def make_serializer():
    # LangGraph only loads saved objects of types we allow, so list our Pydantic models here
    allowed = [
        ("app.schemas.request", "HiringRequest"),
        ("app.schemas.request", "RequestAssessment"),
        ("app.schemas.request", "ClarificationQA"),
        ("app.schemas.search", "SearchPlan"),
        ("app.schemas.search", "Posting"),
        ("app.schemas.analysis", "PostingSkills"),
        ("app.schemas.analysis", "MarketAnalysis"),
        ("app.schemas.analysis", "SalaryStats"),
        ("app.schemas.analysis", "SkillStat"),
        ("app.schemas.analysis", "DemandStats"),
        ("app.schemas.analysis", "CompanyCount"),
        ("app.schemas.brief", "MarketBrief"),
        ("app.schemas.brief", "Fact"),
        ("app.schemas.brief", "Insight"),
        ("app.schemas.brief", "PostingLink"),
    ]
    return JsonPlusSerializer(allowed_msgpack_modules=allowed)


if __name__ == "__main__":
    # Print a Mermaid diagram of the graph (paste into https://mermaid.live or a GitHub .md file)
    print(build_graph().get_graph().draw_mermaid())
