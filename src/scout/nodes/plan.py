"""Search planning and the optional plan-review pause (human-in-the-loop #2)."""
from __future__ import annotations

import json

from langchain_core.messages import HumanMessage
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import ValidationError

from scout import config, prompts
from scout.context import ScoutContext
from scout.llm import safe_structured
from scout.schemas import HiringRequest, SearchPlan
from scout.state import ScoutState


def fallback_plan(req: HiringRequest) -> SearchPlan:
    role = req.role or "jobs"
    loc = req.location or ""
    return SearchPlan(
        title_variants=[role],
        where=loc,
        country_code=req.country_code or "us",
        area_keywords=[loc.split(",")[0].strip()] if loc else [],
        include_remote=req.work_mode == "remote",
        rationale="Fallback plan (LLM planner unavailable): the role as given.",
    )


def sanitize_plan(plan: SearchPlan, req: HiringRequest) -> SearchPlan:
    """Clamp LLM output to safe values; the country always comes from the parsed request."""
    variants = list(dict.fromkeys(v.strip() for v in plan.title_variants if v and v.strip()))[:5]
    plan.title_variants = variants or [req.role or "jobs"]
    if req.country_code in config.SUPPORTED_COUNTRIES:
        plan.country_code = req.country_code
    plan.country_code = (plan.country_code or "us").lower()
    plan.max_days_old = max(1, min(int(plan.max_days_old or 30), 365))
    plan.target_postings = max(30, min(int(plan.target_postings or 100), config.MAX_ANALYSED_POSTINGS))
    plan.area_keywords = [k for k in plan.area_keywords if k and k.strip()][:6]
    return plan


def kickoff_message(plan: SearchPlan, round_no: int, extra: str = "") -> HumanMessage:
    return HumanMessage(
        f"Fetch round {round_no}. Run the searches for this plan: {plan.model_dump_json()}. {extra}".strip()
    )


def plan_search(state: ScoutState) -> dict:
    req = state["request"]
    payload = {
        "request": req.model_dump(),
        "clarifications": [q.model_dump() for q in state.get("qa_log", [])],
        "assumptions": state.get("assumptions", []),
    }
    plan, err = safe_structured(SearchPlan, prompts.PLAN, json.dumps(payload, indent=1), kind="primary")
    notes = []
    if plan is None:
        plan = fallback_plan(req)
        notes.append(f"Planner LLM failed ({err}); used fallback plan.")
    plan = sanitize_plan(plan, req)
    notes.append(f"Search plan: titles={plan.title_variants}, where='{plan.where}', country={plan.country_code}, last {plan.max_days_old} days.")
    return {
        "plan": plan,
        "broaden_level": 0,
        "tool_calls_this_round": 0,
        "messages": [kickoff_message(plan, 1)],
        "run_notes": notes,
    }


def route_plan_review(state: ScoutState, runtime: Runtime[ScoutContext]) -> str:
    ctx = runtime.context
    auto = ctx.auto_approve_plan if ctx is not None else config.AUTO_APPROVE_PLAN_DEFAULT
    return "fetch_agent" if auto else "review_plan"


def review_plan(state: ScoutState) -> dict:
    """Pause so the user can approve or edit the search plan before any API calls are made."""
    plan = state["plan"]
    resume = interrupt({"type": "plan_review", "plan": plan.model_dump()})
    # ---- after resume
    action = (resume or {}).get("action", "approve") if isinstance(resume, dict) else "approve"
    if action != "edit":
        return {"run_notes": ["User approved the search plan."]}
    try:
        edited = SearchPlan.model_validate({**plan.model_dump(), **(resume.get("plan") or {})})
    except ValidationError as e:
        return {"run_notes": [f"Plan edit rejected as invalid ({e.error_count()} errors); kept original plan."]}
    edited = sanitize_plan(edited, state["request"])
    return {
        "plan": edited,
        "messages": [HumanMessage(f"The user edited the plan. Use this plan instead: {edited.model_dump_json()}")],
        "run_notes": [f"User edited the search plan: titles={edited.title_variants}, where='{edited.where}'."],
    }
