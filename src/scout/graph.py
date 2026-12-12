"""The Talent Market Scout graph.

START -> intake -> assess_clarity --(clear)--> plan_search
                         |  ^ (unclear)            |--(auto-approve)--> fetch_agent <-> tools
                         v  |                      '--(review)--> review_plan --^
                      ask_user (interrupt)                          fetch_agent --(done)--> collect
                         ...after 2 rounds -> proceed_with_assumptions -> plan_search
collect --(enough or retries used)--> Send x N analyze_batch --> aggregate --> write_brief
collect --(too few, retries left)--> broaden --> fetch_agent
write_brief -> validate_brief --(errors, attempts left)--> write_brief
                              --(ok)--> render -> END
assess_clarity --(unsupported market / nothing searchable)--> cannot_search -> render
"""
from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.memory import InMemoryStore

from scout.context import ScoutContext
from scout.nodes.analyze import aggregate, analyze_batch
from scout.nodes.brief import route_validation, validate_brief, write_brief
from scout.nodes.fetch import TOOLS, broaden, collect, fetch_agent, route_enough, route_fetch
from scout.nodes.finish import cannot_search, render
from scout.nodes.intake import ask_user, assess_clarity, intake, proceed_with_assumptions, route_clarity
from scout.nodes.plan import plan_search, review_plan, route_plan_review
from scout.state import ScoutState


# Our state holds Pydantic models; allow-list them for (de)serialisation from checkpoints.
_STATE_TYPES = [
    "HiringRequest", "ClarifyingQuestion", "ClarityAssessment", "QA", "SearchPlan", "Posting",
    "PostingExtraction", "Theme", "BatchResult", "SalaryStats", "SkillStat", "EmployerStat", "ThemeStat",
    "DemandStats", "OutlookSignals", "MarketStats", "InsightDraft", "BriefDraft", "Insight", "SalaryBand",
    "Recommendations", "HiringOutlook", "RunNotes", "MarketBrief",
]


def make_serde() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=[("scout.schemas", t) for t in _STATE_TYPES])


def build_builder() -> StateGraph:
    g = StateGraph(ScoutState, context_schema=ScoutContext)

    g.add_node("intake", intake)
    g.add_node("assess_clarity", assess_clarity)
    g.add_node("ask_user", ask_user)
    g.add_node("proceed_with_assumptions", proceed_with_assumptions)
    g.add_node("cannot_search", cannot_search)
    g.add_node("plan_search", plan_search)
    g.add_node("review_plan", review_plan)
    g.add_node("fetch_agent", fetch_agent)
    g.add_node("tools", ToolNode(TOOLS))
    g.add_node("collect", collect)
    g.add_node("broaden", broaden)
    g.add_node("analyze_batch", analyze_batch)
    g.add_node("aggregate", aggregate)
    g.add_node("write_brief", write_brief)
    g.add_node("validate_brief", validate_brief)
    g.add_node("render", render)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_clarity")
    # Decision 1: is the request clear?
    g.add_conditional_edges("assess_clarity", route_clarity,
                            ["ask_user", "plan_search", "proceed_with_assumptions", "cannot_search"])
    g.add_edge("ask_user", "intake")                       # re-parse the request with the answers
    g.add_edge("proceed_with_assumptions", "plan_search")
    g.add_edge("cannot_search", "render")
    # Optional second pause: review the plan
    g.add_conditional_edges("plan_search", route_plan_review, ["review_plan", "fetch_agent"])
    g.add_edge("review_plan", "fetch_agent")
    # Tool-calling loop
    g.add_conditional_edges("fetch_agent", route_fetch, ["tools", "collect"])
    g.add_edge("tools", "fetch_agent")
    # Decision 2: enough postings? (returns Send objects for the parallel fan-out)
    g.add_conditional_edges("collect", route_enough, ["broaden", "analyze_batch", "aggregate"])
    g.add_edge("broaden", "fetch_agent")
    g.add_edge("analyze_batch", "aggregate")
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", "validate_brief")
    # Decision 3: does the brief pass validation?
    g.add_conditional_edges("validate_brief", route_validation, ["write_brief", "render"])
    g.add_edge("render", END)
    return g


def build_graph(checkpointer=None, store=None):
    """Compile with a checkpointer (needed for interrupt/resume) and a Store (long-term preferences)."""
    return build_builder().compile(
        checkpointer=checkpointer if checkpointer is not None else InMemorySaver(serde=make_serde()),
        store=store if store is not None else InMemoryStore(),
    )


def build_persistent_graph(db_path: str = ".cache/scout.sqlite"):
    """Checkpoints and preferences survive process restarts (used by the web UI)."""
    import sqlite3
    from pathlib import Path

    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.store.sqlite import SqliteStore

    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    saver = SqliteSaver(conn, serde=make_serde())
    # SqliteStore manages its own BEGIN/COMMIT, so its connection must be in autocommit mode.
    store_conn = sqlite3.connect(db_path.replace(".sqlite", "_store.sqlite"), check_same_thread=False, isolation_level=None)
    store = SqliteStore(store_conn)
    store.setup()
    return build_builder().compile(checkpointer=saver, store=store)


# For `langgraph dev` / LangGraph Studio (the platform supplies its own checkpointer and store).
graph = build_builder().compile()
