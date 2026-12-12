"""The graph state: every field the nodes read or write, grouped by stage.

Reducers (the second argument of Annotated) decide how a node's update is merged:
  * no reducer      -> last write wins
  * operator.add    -> lists are appended; lets parallel Send branches all write batch_results
  * add_messages    -> the fetch agent's conversation; pairs tool calls with tool results
  * merge_postings  -> custom: de-duplicates postings on every write (first fetch and retries)
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from scout.analysis.dedupe import merge_postings
from scout.schemas import (
    QA,
    BatchResult,
    ClarityAssessment,
    HiringRequest,
    MarketBrief,
    MarketStats,
    Posting,
    SearchPlan,
)


class ScoutState(TypedDict, total=False):
    # ---- input / intake
    raw_request: str                                  # what the user typed (+ appended clarifications)
    user_id: str                                      # namespace for long-term preferences (Store)
    request: HiringRequest                            # parsed role / location / seniority / currency
    used_preferences: dict[str, Any]                  # preferences loaded from the Store this run

    # ---- clarification (human-in-the-loop #1)
    clarity: ClarityAssessment                        # latest verdict from the clarity judge
    clarify_rounds: int                               # pauses so far (capped by MAX_CLARIFY_ROUNDS)
    qa_log: Annotated[list[QA], operator.add]         # every question asked and answer given
    assumptions: Annotated[list[str], operator.add]   # what we assumed instead of asking

    # ---- search (human-in-the-loop #2 is the optional plan review)
    plan: SearchPlan                                  # current plan (rewritten by broaden)
    broaden_level: int                                # 0, 1, 2 = retries used
    messages: Annotated[list[AnyMessage], add_messages]  # fetch agent conversation (tool calls/results)
    tool_calls_this_round: int                        # cap per fetch round
    processed_tool_ids: list[str]                     # tool results already collected
    postings: Annotated[list[Posting], merge_postings]   # all unique postings fetched so far
    n_fetched_raw: int                                # postings returned before de-duplication
    total_market_count: int                           # largest Adzuna "count" seen
    queries_run: Annotated[list[str], operator.add]
    title_relevance: dict[str, str]                   # unique title -> relevant/borderline/irrelevant
    relevant_ids: list[str]                           # postings passing location + title checks
    n_location_dropped: int
    fetch_errors: Annotated[list[str], operator.add]

    # ---- analysis (map: LLM per batch, reduce: code)
    batch_results: Annotated[list[BatchResult], operator.add]
    stats: MarketStats                                # single source of truth for every number

    # ---- output
    brief_draft: Any                                  # BriefDraft from the LLM (pre-validation)
    brief: MarketBrief                                # final, validated brief
    brief_attempts: int
    validation_errors: list[str]
    run_notes: Annotated[list[str], operator.add]     # human-readable trail of decisions
    output_dir: str                                   # where brief.json / brief.md were written


class BatchInput(TypedDict):
    """Private state for one analyze_batch branch (sent with the Send API)."""

    batch_id: int
    postings: list[Posting]
    request: HiringRequest
