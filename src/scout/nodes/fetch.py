"""Gathering postings: the tool-calling agent, collection/relevance, the 'enough?' decision, broadening.

* fetch_agent  - the LLM decides which searches to run (titles, pages, title_only) via search_jobs.
* tools        - LangGraph ToolNode executes the calls (in parallel when several are issued).
* collect      - pulls postings out of ToolMessage artifacts, filters by location, classifies titles.
* route_enough - decision 2: enough relevant postings -> fan out analysis; else broaden (max 2).
* broaden      - deterministic widening ladder; the agent then searches again.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.types import Send
from pydantic import BaseModel, Field

from scout import config, prompts
from scout.analysis.dedupe import fingerprint
from scout.llm import get_backend, safe_structured
from scout.nodes.plan import kickoff_message
from scout.schemas import Posting, SearchPlan
from scout.state import ScoutState
from scout.tools.adzuna import search_jobs

TOOLS = [search_jobs]


# ------------------------------------------------------------------ fetch agent
def _manual_tool_calls(plan: SearchPlan) -> AIMessage:
    """Fallback if the agent LLM is unavailable: one search per title variant."""
    calls = [
        {
            "name": "search_jobs",
            "args": {"what": t, "where": plan.where, "country": plan.country_code, "max_days_old": plan.max_days_old},
            "id": f"manual_{uuid.uuid4().hex[:8]}",
            "type": "tool_call",
        }
        for t in plan.title_variants
    ]
    return AIMessage(content="(fallback) searching each title variant", tool_calls=calls)


def fetch_agent(state: ScoutState) -> dict:
    plan = state["plan"]
    used = state.get("tool_calls_this_round", 0)
    budget = config.MAX_TOOL_CALLS_PER_FETCH
    system = prompts.FETCH_AGENT.format(
        plan=plan.model_dump_json(indent=1), country=plan.country_code, max_days_old=plan.max_days_old,
        target=plan.target_postings, budget=max(budget - used, 0),
    )
    try:
        model = get_backend().tool_model(TOOLS)
        response = model.invoke([SystemMessage(system)] + list(state.get("messages", [])))
    except Exception as e:
        if used == 0:
            response = _manual_tool_calls(plan)
            return {"messages": [response], "tool_calls_this_round": used + len(response.tool_calls),
                    "run_notes": [f"Fetch agent LLM failed ({type(e).__name__}); ran one search per title variant."]}
        return {"messages": [AIMessage(content=f"Stopping fetch: agent error {type(e).__name__}.")],
                "fetch_errors": [f"fetch agent error: {e}"]}
    n_calls = len(getattr(response, "tool_calls", []) or [])
    return {"messages": [response], "tool_calls_this_round": used + n_calls}


def route_fetch(state: ScoutState) -> str:
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None) or []
    if calls and state.get("tool_calls_this_round", 0) <= config.MAX_TOOL_CALLS_PER_FETCH:
        return "tools"
    return "collect"


# ------------------------------------------------------------------ collect
class TitleVerdict(BaseModel):
    title: str
    verdict: str = Field(description="relevant | borderline | irrelevant")


class TitleVerdicts(BaseModel):
    items: list[TitleVerdict]


def _keyword_relevance(title: str, role: str) -> str:
    core = [w for w in role.lower().split() if len(w) > 2 and w not in {"senior", "junior", "lead", "sr", "jr"}]
    t = title.lower()
    if core and all(w in t for w in core):
        return "relevant"
    if core and any(w in t for w in core):
        return "borderline"
    return "irrelevant"


def classify_titles(titles: list[str], role: str, seniority: str) -> tuple[dict[str, str], str | None]:
    if not titles:
        return {}, None
    out: dict[str, str] = {}
    err = None
    for i in range(0, len(titles), 120):
        chunk = titles[i : i + 120]
        res, e = safe_structured(
            TitleVerdicts, prompts.TITLE_RELEVANCE.format(role=role, seniority=seniority),
            json.dumps(chunk, ensure_ascii=False), kind="extraction",
        )
        if res:
            for item in res.items:
                v = item.verdict.lower().strip()
                out[item.title] = v if v in {"relevant", "borderline", "irrelevant"} else "borderline"
        err = err or e
    for t in titles:  # anything the model skipped, or everything if it failed
        out.setdefault(t, _keyword_relevance(t, role))
    return out, err


def location_ok(p: Posting, plan: SearchPlan) -> bool:
    if not plan.area_keywords:
        return True
    hay = " ".join(p.area + [p.location]).lower()
    if any(k.lower() in hay for k in plan.area_keywords):
        return True
    if plan.include_remote and ("remote" in hay or "remote" in p.title.lower()):
        return True
    return False


def collect(state: ScoutState) -> dict:
    plan = state["plan"]
    req = state["request"]
    messages = state.get("messages", [])
    processed = set(state.get("processed_tool_ids", []))
    new_postings: list[Posting] = []
    queries: list[str] = []
    errors: list[str] = []
    market = state.get("total_market_count", 0)
    n_raw = state.get("n_fetched_raw", 0)
    patch: list[ToolMessage] = []

    # Close any tool calls we decided not to run (budget), so the conversation stays valid.
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    last = messages[-1] if messages else None
    for tc in (getattr(last, "tool_calls", None) or []):
        if tc["id"] not in answered:
            patch.append(ToolMessage(content="Skipped: tool-call budget for this round reached.", tool_call_id=tc["id"]))

    for m in messages:
        if not isinstance(m, ToolMessage) or m.tool_call_id in processed:
            continue
        processed.add(m.tool_call_id)
        content = str(m.content)
        if content.startswith("ERROR") or m.status == "error":
            errors.append(content[:300])
        else:
            queries.append(content.split("]")[0].lstrip("["))
        for d in (m.artifact or []):
            d = dict(d)
            market = max(market, int(d.pop("_market_count", 0) or 0))
            try:
                new_postings.append(Posting.model_validate(d))
            except Exception:
                continue
    n_raw += len(new_postings)

    # Combine with what we already have (the reducer will dedupe the state copy the same way).
    from scout.analysis.dedupe import merge_postings
    all_postings = merge_postings(state.get("postings", []), new_postings)

    in_area = [p for p in all_postings if location_ok(p, plan)]
    n_loc_dropped = len(all_postings) - len(in_area)
    # Exclude whole phrases only ("civil engineer"), never single words shared with the role itself.
    role_words = {w.lower() for w in (req.role or "").split()}
    excl = [t.lower().strip() for t in plan.exclude_terms if t.strip() and not set(t.lower().split()) <= role_words]
    in_area = [p for p in in_area if not any(phrase in p.title.lower() for phrase in excl)]

    known = dict(state.get("title_relevance", {}))
    unseen = sorted({p.title for p in in_area} - set(known))
    verdicts, err = classify_titles(unseen, req.role or "", req.seniority)
    known.update(verdicts)

    order = {"relevant": 0, "borderline": 1}
    candidates = [p for p in in_area if known.get(p.title) in order]
    candidates.sort(key=lambda p: (order[known[p.title]], -(p.created.timestamp() if p.created else 0)))
    n_relevant = sum(1 for p in candidates if known.get(p.title) == "relevant")

    notes = [
        f"Fetch round {state.get('broaden_level', 0) + 1}: {len(new_postings)} new postings, "
        f"{len(all_postings)} unique total, {n_loc_dropped} outside the target area, "
        f"{n_relevant} with relevant titles (+{len(candidates) - n_relevant} borderline)."
    ]
    if err:
        notes.append(f"Title classifier fell back to keyword matching for some titles ({err[:120]}).")
    return {
        "messages": patch,
        "postings": new_postings,
        "processed_tool_ids": sorted(processed),
        "n_fetched_raw": n_raw,
        "total_market_count": market,
        "queries_run": queries,
        "fetch_errors": errors,
        "title_relevance": known,
        "relevant_ids": [p.id for p in candidates],
        "n_location_dropped": n_loc_dropped,
        "run_notes": notes,
    }


def n_relevant(state: ScoutState) -> int:
    tr = state.get("title_relevance", {})
    by_id = {p.id: p for p in state.get("postings", [])}
    return sum(1 for i in state.get("relevant_ids", []) if i in by_id and tr.get(by_id[i].title) == "relevant")


# ------------------------------------------------------------------ decision 2
def make_batches(state: ScoutState) -> list[Send]:
    by_id = {p.id: p for p in state.get("postings", [])}
    chosen = [by_id[i] for i in state.get("relevant_ids", []) if i in by_id][: config.MAX_ANALYSED_POSTINGS]
    size = config.BATCH_SIZE
    return [
        Send("analyze_batch", {"batch_id": k, "postings": chosen[i : i + size], "request": state["request"]})
        for k, i in enumerate(range(0, len(chosen), size))
    ]


def route_enough(state: ScoutState):
    """Enough relevant postings? -> parallel analysis (Send). Too few and retries left? -> broaden."""
    if n_relevant(state) >= config.MIN_RELEVANT_POSTINGS or state.get("broaden_level", 0) >= config.MAX_BROADEN_RETRIES:
        sends = make_batches(state)
        return sends if sends else "aggregate"   # nothing to analyse -> straight to an 'insufficient data' brief
    return "broaden"


# ------------------------------------------------------------------ broaden
def _parent_region(state: ScoutState, plan: SearchPlan) -> str | None:
    """Use Adzuna's location hierarchy (e.g. ['US','Texas','Travis County','Austin']) to find the parent area."""
    where = (plan.where or "").lower()
    if not where:
        return None
    for p in state.get("postings", []):
        area = [a for a in p.area]
        for i, a in enumerate(area):
            if a.lower() == where and i >= 2:      # skip country level (index 0)
                return area[1]
    return None


def broaden(state: ScoutState) -> dict:
    level = state.get("broaden_level", 0) + 1
    plan = state["plan"].model_copy(deep=True)
    have = n_relevant(state)
    if level == 1:
        plan.max_days_old = max(plan.max_days_old, 90)
        seniority_words = {"senior", "junior", "lead", "principal", "staff", "sr", "jr", "sr.", "jr.", "entry", "level"}
        stripped = [" ".join(w for w in t.split() if w.lower() not in seniority_words) for t in plan.title_variants]
        plan.title_variants = list(dict.fromkeys(plan.title_variants + [s for s in stripped if s]))[:5]
        change = "widened the date range to 90 days and dropped seniority prefixes; also try 2 more common title synonyms"
    else:
        parent = _parent_region(state, plan)
        if parent:
            plan.where = parent
            plan.area_keywords = [parent]
            change = f"widened the location from the city to {parent}"
        else:
            plan.where = ""
            plan.area_keywords = []
            change = "widened the location to the whole country"
        plan.include_remote = True
    note = f"Only {have} relevant postings (< {config.MIN_RELEVANT_POSTINGS}); retry {level}/{config.MAX_BROADEN_RETRIES}: {change}."
    return {
        "plan": plan,
        "broaden_level": level,
        "tool_calls_this_round": 0,
        "messages": [kickoff_message(plan, level + 1, f"Broadened: {change}. Skip queries you already ran.")],
        "run_notes": [note],
        "assumptions": [f"Search broadened ({change}) because the original search found too few postings."],
    }
