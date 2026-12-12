import operator
from typing import Annotated, Optional, TypedDict

from scout.schemas import ClarificationQA, HiringRequest, RequestAssessment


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

    # notes that go into the final brief
    assumptions: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
