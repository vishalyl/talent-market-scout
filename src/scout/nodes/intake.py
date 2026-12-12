"""Intake, clarity check and the clarification pause (human-in-the-loop #1).

Design: the LLM call (assess_clarity) and the pause (ask_user) are separate nodes. On resume
LangGraph re-runs the interrupted node from its first line, so ask_user contains nothing before
interrupt() that costs money or could change: the questions shown are exactly the ones answered.
"""
from __future__ import annotations

import json
import re
from typing import Any

from langgraph.runtime import Runtime
from langgraph.types import interrupt

from scout import config, prompts
from scout.context import ScoutContext
from scout.llm import safe_structured
from scout.schemas import QA, ClarifyingQuestion, ClarityAssessment, HiringRequest
from scout.state import ScoutState

PREFS_NAMESPACE = ("prefs",)

AMBIGUOUS_ROLE_WORDS = {
    "engineer", "analyst", "consultant", "manager", "designer", "associate", "technician",
    "specialist", "officer", "executive", "coordinator", "administrator", "architect", "scientist",
}
US_STATES = {
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado", "connecticut", "delaware",
    "florida", "georgia", "hawaii", "idaho", "illinois", "indiana", "iowa", "kansas", "kentucky",
    "louisiana", "maine", "maryland", "massachusetts", "michigan", "minnesota", "mississippi",
    "missouri", "montana", "nebraska", "nevada", "new hampshire", "new jersey", "new mexico",
    "new york state", "north carolina", "north dakota", "ohio", "oklahoma", "oregon", "pennsylvania",
    "rhode island", "south carolina", "south dakota", "tennessee", "texas", "utah", "vermont",
    "virginia", "washington state", "west virginia", "wisconsin", "wyoming",
}
BROAD_REGIONS = {"india", "usa", "us", "united states", "uk", "united kingdom", "europe", "germany",
                 "australia", "canada", "remote", "anywhere", "worldwide", "global", "asia"}
VAGUE_ANSWERS = {"", "idk", "not sure", "any", "anything", "whatever", "dont know", "don't know",
                 "no idea", "both", "all", "none", "skip", "n/a", "na", "?"}


# ------------------------------------------------------------------ intake
def _fallback_parse(text: str) -> HiringRequest:
    first = text.split("\n")[0]
    parts = [p.strip() for p in re.split(r",| in ", first, maxsplit=1)]
    return HiringRequest(role=parts[0] or None, location=parts[1] if len(parts) > 1 and parts[1] else None)


def intake(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Parse the free-text request into a typed HiringRequest; apply saved preferences."""
    raw = state.get("raw_request", "").strip()
    notes: list[str] = []
    req, err = safe_structured(HiringRequest, prompts.INTAKE, raw, kind="primary")
    if req is None:
        req = _fallback_parse(raw)
        notes.append(f"Intake LLM failed ({err}); parsed request with a simple rule.")

    if req.country_code:
        req.country_code = req.country_code.lower().strip()

    used: dict[str, Any] = {}
    store = runtime.store
    user_id = state.get("user_id") or "default"
    if store is not None:
        item = store.get(PREFS_NAMESPACE + (user_id,), "defaults")
        prefs = item.value if item else {}
        if not req.currency and prefs.get("currency"):
            req.currency = prefs["currency"]
            used["currency"] = prefs["currency"]
            notes.append(f"Used saved preference: report pay in {prefs['currency']}.")
        if req.seniority == "any" and prefs.get("seniority") and prefs["seniority"] != "any":
            # only a soft default: noted, not applied, because seniority changes the search a lot
            notes.append(f"Saved seniority preference '{prefs['seniority']}' not applied (not stated in this request).")

    return {"request": req, "used_preferences": used, "run_notes": notes}


# ------------------------------------------------------------------ clarity
def rule_check(req: HiringRequest) -> ClarityAssessment:
    """Deterministic ambiguity checks: make the obvious cases (missing / one-word roles, states) reliable."""
    questions: list[ClarifyingQuestion] = []
    amb: list[str] = []
    assume: list[str] = []
    role = (req.role or "").strip()
    loc = (req.location or "").strip()
    if not role:
        amb.append("No role given.")
        questions.append(ClarifyingQuestion(question="Which role are you hiring for?", options=[]))
    elif role.lower() in AMBIGUOUS_ROLE_WORDS or (len(role.split()) == 1 and role.lower().rstrip("s") in AMBIGUOUS_ROLE_WORDS):
        amb.append(f"'{role}' covers several professions.")
        opts = {
            "engineer": ["Software", "Civil", "Mechanical", "Electrical"],
            "analyst": ["Data", "Business", "Financial"],
            "designer": ["UX/UI", "Graphic", "Interior", "Mechanical"],
            "manager": ["Product", "Project", "Sales", "Operations"],
            "scientist": ["Data", "Research", "Clinical"],
        }.get(role.lower().rstrip("s"), [])
        questions.append(ClarifyingQuestion(question=f"Which kind of {role.lower()}?", options=opts))
        assume.append(f"'{role}' interpreted as the most common posting type: {opts[0] + ' ' if opts else ''}{role}.")
    if not loc:
        amb.append("No location given.")
        questions.append(ClarifyingQuestion(question="Which city or region should we look at?", options=[]))
    elif loc.lower() in {"remote", "anywhere", "worldwide", "global"}:
        amb.append(f"'{loc}' does not say which country's job market to search.")
        questions.append(ClarifyingQuestion(
            question="Remote roles based in which country?",
            options=["United States", "United Kingdom", "India", "Canada", "Australia"],
        ))
        assume.append("Searched remote roles in the United States.")
    elif loc.lower() in US_STATES or loc.lower() in BROAD_REGIONS:
        amb.append(f"'{loc}' spans several labour markets.")
        questions.append(ClarifyingQuestion(
            question=f"Should we look at all of {loc}, or a specific city?",
            options=[f"All of {loc}", "A specific city (type it)"],
        ))
        assume.append(f"Searched all of {loc}.")
    return ClarityAssessment(is_clear=not questions, ambiguities=amb, questions=questions[:3],
                             assumptions_if_unanswered=assume)


def assess_clarity(state: ScoutState) -> dict:
    """Decide whether we need to ask the user anything. Rules first, LLM for the subtle cases."""
    req = state["request"]
    rounds = state.get("clarify_rounds", 0)
    if req.country_code and req.country_code not in config.SUPPORTED_COUNTRIES and req.role and req.location:
        return {"clarity": ClarityAssessment(is_clear=True)}   # routed to unsupported_market

    rules = rule_check(req)
    qa = state.get("qa_log", [])
    payload = {
        "request": req.model_dump(),
        "previous_questions_and_answers": [q.model_dump() for q in qa],
        "rule_based_flags": rules.ambiguities,
        "clarification_rounds_used": rounds,
    }
    llm, err = safe_structured(ClarityAssessment, prompts.CLARITY, json.dumps(payload, indent=1), kind="primary")
    notes = [f"Clarity LLM failed ({err}); used rule-based check."] if err else []

    verdict = llm or rules
    # Rules guarantee the obvious cases on the first pass (e.g. 'Engineer, Texas'), even if the LLM says clear.
    if rounds == 0 and not rules.is_clear and verdict.is_clear:
        verdict = rules
    # Missing role/location can never be "clear".
    if not req.role or not req.location:
        verdict = rules if not rules.is_clear else verdict
    verdict.questions = verdict.questions[:3]
    if not verdict.is_clear and not verdict.questions:
        verdict.is_clear = True   # nothing concrete to ask -> proceed
    return {"clarity": verdict, "run_notes": notes}


def route_clarity(state: ScoutState) -> str:
    req = state["request"]
    clarity = state["clarity"]
    rounds_used_up = state.get("clarify_rounds", 0) >= config.MAX_CLARIFY_ROUNDS
    if req.country_code and req.country_code not in config.SUPPORTED_COUNTRIES and req.role and req.location:
        return "cannot_search"            # market not covered by the jobs API
    if rounds_used_up and (not req.role or (not req.location and not req.country_code)):
        return "cannot_search"            # still no role/location after asking twice
    if clarity.is_clear:
        return "plan_search"
    if rounds_used_up:
        return "proceed_with_assumptions"
    return "ask_user"


def proceed_with_assumptions(state: ScoutState) -> dict:
    """Clarification budget used up: continue on the judge's stated assumptions and record them."""
    clarity = state["clarity"]
    assumptions = clarity.assumptions_if_unanswered or [f"Proceeded despite: {a}" for a in clarity.ambiguities]
    return {"assumptions": assumptions,
            "run_notes": [f"Stopped asking after {config.MAX_CLARIFY_ROUNDS} rounds; proceeding on stated assumptions."]}


# ------------------------------------------------------------------ the pause
def _normalise_answers(resume: Any, questions: list[ClarifyingQuestion]) -> list[str]:
    """Accept {question: answer}, {"answers": [...]}, a list, or one free-text string."""
    if isinstance(resume, dict) and "answers" in resume:
        resume = resume["answers"]
    if isinstance(resume, dict):
        return [str(resume.get(q.question, resume.get(str(i), ""))).strip() for i, q in enumerate(questions)]
    if isinstance(resume, list):
        vals = [str(v).strip() for v in resume]
        return (vals + [""] * len(questions))[: len(questions)]
    text = str(resume or "").strip()
    return [text] + [""] * (len(questions) - 1) if len(questions) > 1 else [text]


def ask_user(state: ScoutState) -> dict:
    """Pause the graph and show the user 1-3 questions. Resumed with Command(resume=answers)."""
    questions = state["clarity"].questions[:3]
    resume = interrupt({
        "type": "clarification",
        "questions": [q.model_dump() for q in questions],
        "request": state["request"].model_dump(),
        "round": state.get("clarify_rounds", 0) + 1,
    })
    # ---- everything below runs only after the user answered
    answers = _normalise_answers(resume, questions)
    qa = [QA(question=q.question, answer=a or "(no answer)") for q, a in zip(questions, answers)]
    vague = [x for x in qa if x.answer.lower().strip(" .!") in VAGUE_ANSWERS or x.answer == "(no answer)"]
    raw = state["raw_request"] + "\nClarifications:\n" + "\n".join(f"- {x.question} -> {x.answer}" for x in qa)
    notes = [f"Asked {len(qa)} clarifying question(s); {len(vague)} vague/empty answer(s)."]
    return {"qa_log": qa, "clarify_rounds": state.get("clarify_rounds", 0) + 1, "raw_request": raw, "run_notes": notes}
