"""Graph wiring. Read this file to see the whole agent at a glance."""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from scout import nodes
from scout.routing import route_after_assess
from scout.state import ScoutState


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)

    g.add_node("intake", nodes.intake)
    g.add_node("assess_request", nodes.assess_request)
    g.add_node("ask_user", nodes.ask_user)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("fetch_postings", nodes.fetch_postings)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_request")
    # Decision 1: clear -> plan, unclear -> pause and ask
    g.add_conditional_edges("assess_request", route_after_assess, ["ask_user", "plan_search"])
    # After the user answers, re-assess with the answers in state
    g.add_edge("ask_user", "assess_request")
    g.add_edge("plan_search", "fetch_postings")
    g.add_edge("fetch_postings", END)

    # The checkpointer saves state after every node under a thread_id.
    # Without it, interrupt() cannot work: there'd be nothing to resume from.
    if checkpointer is None:
        checkpointer = InMemorySaver(serde=make_serializer())
    return g.compile(checkpointer=checkpointer)


def make_serializer():
    # LangGraph only loads saved objects of types we allow, so list our Pydantic models here
    allowed = [
        ("scout.schemas", "HiringRequest"),
        ("scout.schemas", "RequestAssessment"),
        ("scout.schemas", "ClarificationQA"),
        ("scout.schemas", "SearchPlan"),
        ("scout.schemas", "Posting"),
    ]
    return JsonPlusSerializer(allowed_msgpack_modules=allowed)


if __name__ == "__main__":
    # Print a Mermaid diagram of the graph (paste into https://mermaid.live or a GitHub .md file)
    print(build_graph().get_graph().draw_mermaid())
