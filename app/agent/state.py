import operator
from typing import Annotated, Optional, TypedDict

from app.schemas.analysis import MarketAnalysis, PostingSkills
from app.schemas.brief import MarketBrief
from app.schemas.request import ClarificationQA, HiringRequest, RequestAssessment
from app.schemas.search import Posting, SearchPlan


class ScoutState(TypedDict, total=False):
    """Shared state that every node reads from and writes to.

    Normal fields get replaced when a node returns them.
    Fields with operator.add get appended to instead (old list + new list),
    so we don't lose earlier questions, assumptions or errors.
    """

    # what the user asked for (we never change this)
    request: HiringRequest

    # clarification step
    assessment: Optional[RequestAssessment]  # latest LLM check of the request
    clarifications: Annotated[list[ClarificationQA], operator.add]  # all questions + answers
    clarify_rounds: int  # how many times we paused to ask
    side_questions: int  # questions the user asked us while we waited for answers (don't use up a round)

    # search and fetch step
    search_plan: Optional[SearchPlan]  # titles, location, date range we search with
    postings: list[Posting]  # all postings found so far, duplicates removed
    market_total: int  # how many matching jobs Adzuna says exist (it only sends us 50 per call)
    fetch_attempts: int  # how many times we ran fetch_postings
    fetch_log: Annotated[list[str], operator.add]  # what each search returned, for the run notes

    # analysis step
    skill_batch: list[Posting]  # only inside one parallel extract_skills run (sent with Send)
    skill_role: str  # role name sent along with each batch
    posting_skills: Annotated[list[PostingSkills], operator.add]  # every batch adds its results
    analysis: Optional[MarketAnalysis]  # pay, skills and demand numbers

    # brief step
    brief: Optional[MarketBrief]  # the final, checked market brief

    # notes that go into the final brief
    assumptions: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]

    # set when we end WITHOUT searching (small talk, a follow-up answer, or still too vague)
    reply: Optional[str]

    # the last brief from earlier in this chat, so follow-up questions can be answered from it
    previous_brief: Optional[MarketBrief]

    # the last few messages of this chat ({"role": "user" or "agent", "text": ...}), for small talk
    chat_history: list[dict]
