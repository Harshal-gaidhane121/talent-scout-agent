"""Command-line runner.

    python cli.py "Data Analyst" "Bangalore"
    python cli.py "Engineer" "Texas" --seniority senior

Shows the human-in-the-loop cycle explicitly:
    invoke(input) -> paused with __interrupt__ -> ask in terminal -> invoke(Command(resume=...))
"""

import argparse
import sys
import uuid

from langgraph.types import Command

from app.agent.graph import build_graph
from app.schemas.request import HiringRequest
from app.utils.render import to_markdown


def _ask_in_terminal(payload: dict) -> list[str]:
    print(f"\n--- The agent needs more detail (round {payload['round']}) ---")
    answers = []
    for i, q in enumerate(payload["questions"], 1):
        answers.append(input(f"Q{i}. {q}\n> "))
    return answers


def run(request: HiringRequest) -> dict:
    graph = build_graph()
    # One thread_id = one run. The checkpointer stores this run's state under it,
    # which is how the resume call finds the paused run again.
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = graph.invoke({"request": request}, config)
    while result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value  # what the node passed to interrupt()
        answers = _ask_in_terminal(payload)
        result = graph.invoke(Command(resume=answers), config)  # same thread_id -> resumes
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Talent Market Scout Agent")
    p.add_argument("role")
    p.add_argument("location")
    p.add_argument("--seniority")
    p.add_argument("--work-mode", choices=["remote", "onsite", "hybrid"])
    p.add_argument("--currency")
    args = p.parse_args()

    req = HiringRequest(
        role=args.role,
        location=args.location,
        seniority=args.seniority,
        work_mode=args.work_mode,
        currency=args.currency,
    )
    final = run(req)

    if final.get("reply"):
        print(f"\n{final['reply']}")
        return

    a = final["assessment"]
    print("\n=== Request interpretation ===")
    print(f"Interpreted role:     {a.interpreted_role}")
    print(f"Interpreted location: {a.interpreted_location} ({a.country_code})")
    print(f"Clear: {a.is_clear}   Clarify rounds: {final.get('clarify_rounds', 0)}")
    for qa in final.get("clarifications", []):
        print(f"  (round {qa.round}) Q: {qa.question}\n             A: {qa.answer}")

    plan = final.get("search_plan")
    if plan:
        print("\n=== Search plan ===")
        print(f"Titles:   {', '.join(plan.title_variants)}")
        print(f"Location: {plan.location or 'whole country'} ({plan.country_code})")
        print(f"Last {plan.max_days_old} days, target {plan.target_postings} postings")

    postings = final.get("postings", [])
    print("\n=== Postings ===")
    for line in final.get("fetch_log", []):
        print(f"  {line}")
    print(f"Unique postings: {len(postings)}   Matching jobs on Adzuna: {final.get('market_total', 0)}")
    for p in postings[:5]:
        print(f"  - {p.title} | {p.company} | {p.location} | {p.created[:10]}")

    print()
    for note in final.get("assumptions", []):
        print(f"  Assumption: {note}")
    for err in final.get("errors", []):
        print(f"  Error: {err}")

    if final.get("brief"):
        print("\n" + "=" * 70 + "\n")
        print(to_markdown(final["brief"]))


if __name__ == "__main__":
    # Windows terminals default to an old encoding that can't print every character the LLM writes
    sys.stdout.reconfigure(encoding="utf-8")
    main()
