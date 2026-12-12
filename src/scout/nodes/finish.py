"""Terminal nodes: cannot_search (unsupported market / unanswerable request) and render (write files)."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from langgraph.runtime import Runtime

from scout import config
from scout.context import ScoutContext
from scout.nodes.intake import PREFS_NAMESPACE
from scout.render_md import render_markdown
from scout.schemas import MarketBrief, RunNotes
from scout.state import ScoutState


def cannot_search(state: ScoutState) -> dict:
    req = state["request"]
    supported = ", ".join(sorted(config.SUPPORTED_COUNTRIES))
    if req.country_code and req.country_code not in config.SUPPORTED_COUNTRIES:
        status = "unsupported_market"
        summary = (f"The jobs data source (Adzuna) does not cover '{req.location}' (country code '{req.country_code}'), "
                   f"so no market brief can be produced. Covered countries: {supported}.")
    else:
        status = "insufficient_data"
        summary = "The request did not include a searchable role and location, even after clarification, so no search was run."
    brief = MarketBrief(
        role=req.role or "", location=req.location or "", generated_at=datetime.now(timezone.utc),
        status=status, summary=summary,
        run_notes=RunNotes(questions_and_answers=state.get("qa_log", []), assumptions=state.get("assumptions", []),
                           notes=state.get("run_notes", []),
                           data_caveats=["No postings were fetched."]),
    )
    return {"brief": brief, "run_notes": [f"Stopped before searching: {status}."]}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "run"


def render(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    brief: MarketBrief = state["brief"]
    ctx = runtime.context
    root = Path(ctx.output_root if ctx else "runs")
    out = root / f"{datetime.now():%Y%m%d-%H%M%S}_{_slug(brief.role + ' ' + brief.location)}"
    notes: list[str] = []
    try:
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
        (out / "brief.md").write_text(render_markdown(brief), encoding="utf-8")
        qa = brief.run_notes.questions_and_answers
        transcript = [f"# Transcript\n", f"**Request:** {state.get('raw_request', '').splitlines()[0] if state.get('raw_request') else ''}\n"]
        transcript += [f"- **Agent asked:** {x.question}\n  **User answered:** {x.answer}" for x in qa] or ["No clarifying questions were asked (request was clear)."]
        (out / "transcript.md").write_text("\n".join(transcript) + "\n", encoding="utf-8")
        # Audit trail: every evidence id in the brief resolves to a line in postings.jsonl
        with (out / "postings.jsonl").open("w", encoding="utf-8") as f:
            for p in state.get("postings", []):
                f.write(p.model_dump_json() + "\n")
    except OSError as e:
        notes.append(f"Could not write output files: {e}")

    # Long-term memory: remember an explicitly stated currency for next time.
    store = runtime.store
    req = state.get("request")
    if store is not None and req is not None and req.currency and "currency" not in (state.get("used_preferences") or {}):
        ns = PREFS_NAMESPACE + (state.get("user_id") or "default",)
        item = store.get(ns, "defaults")
        prefs = dict(item.value) if item else {}
        prefs["currency"] = req.currency.upper()
        store.put(ns, "defaults", prefs)
        notes.append(f"Saved preference: currency={req.currency.upper()}.")
    return {"output_dir": str(out), "run_notes": notes}
