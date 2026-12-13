"""Brief writing (LLM) and validation (code), joined by the third routing decision.

write_brief    - LLM writes the prose (summary, insight statements, title, lead skills, outlook)
                 from a compact table of pre-computed stats ('stat refs'). No raw postings.
validate_brief - code checks every insight cites a real stat ref and every number in the text
                 matches a computed value; fills evidence counts, posting ids, confidence and the
                 salary band itself. Errors -> back to write_brief with feedback (max 2 attempts),
                 then bad insights are dropped and the drop is logged.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from scout import config, prompts
from scout.analysis.confidence import confidence_for
from scout.llm import safe_structured
from scout.schemas import (
    BriefDraft,
    HiringOutlook,
    Insight,
    MarketBrief,
    MarketStats,
    Recommendations,
    RunNotes,
    SalaryBand,
)
from scout.state import ScoutState


# ------------------------------------------------------------------ stat refs
def stat_refs(stats: MarketStats) -> dict[str, dict[str, Any]]:
    """Flatten stats into citable refs: ref -> {value, evidence_count, evidence_ids}."""
    d, s = stats.demand, stats.salary
    all_ids = sorted({i for sk in stats.skills for i in sk.posting_ids})
    refs: dict[str, dict[str, Any]] = {}

    def add(ref, value, n, ids=None):
        if value is None:
            return
        refs[ref] = {"value": value, "evidence_count": n, "evidence_ids": (ids or [])[:10]}

    add("demand.n_analysed", d.n_analysed, d.n_analysed, all_ids)
    add("demand.total_market_count", d.total_market_count, d.n_analysed, all_ids)
    add("demand.pct_last_7d", d.pct_last_7d, d.n_analysed, all_ids)
    add("demand.pct_last_30d", d.pct_last_30d, d.n_analysed, all_ids)
    add("demand.median_age_days", d.median_age_days, d.n_analysed, all_ids)
    add("demand.n_distinct_employers", d.n_distinct_employers, d.n_analysed, all_ids)
    add("demand.top5_employer_share", d.top5_employer_share, d.n_analysed, all_ids)
    add("demand.agency_share", d.agency_share, d.n_analysed, all_ids)
    for e in d.top_employers[:5]:
        add(f"employers:{e.name}", e.count, e.count)
    for mode, c in d.work_mode_counts.items():
        if mode != "unspecified":
            add(f"work_mode:{mode}", {"count": c, "share": round(c / d.n_analysed, 3) if d.n_analysed else 0}, c)
    if s.n_disclosed:
        for k in ("median", "p25", "p75", "min", "max"):
            add(f"salary.{k}", getattr(s, k), s.n_disclosed, s.evidence_ids)
    add("salary.disclosure_share", s.disclosure_share, d.n_analysed, s.evidence_ids)
    add("salary.n_disclosed", s.n_disclosed, d.n_analysed, s.evidence_ids)
    if stats.skill_basis == "market":
        add("skills.market_base", stats.skill_base, stats.skill_base)
    for sk in stats.skills:
        add(f"skills:{sk.skill}", {"count": sk.count, "share": sk.share}, sk.count, sk.posting_ids)
    for t in stats.themes:
        add(f"themes:{t.label}", {"count": t.count, "share": t.share}, t.count, t.posting_ids)
    return refs


def _resolve(ref: str, refs: dict[str, dict]) -> str | None:
    if ref in refs:
        return ref
    low = {k.lower(): k for k in refs}
    return low.get(ref.lower().strip())


# ------------------------------------------------------------------ number checking
_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{2,3})+|\d+(?:\.\d+)?)\s*(%|k\b|K\b|lpa|LPA|lakh|L\b|m\b|M\b)?")


def _allowed_numbers(refs: dict[str, dict], stats: MarketStats) -> list[float]:
    vals: list[float] = []

    def walk(v):
        if isinstance(v, bool):
            return
        if isinstance(v, (int, float)):
            vals.append(float(v))
            if 0 < v <= 1:
                vals.append(round(v * 100, 1))
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)

    for r in refs.values():
        walk(r["value"])
        vals.append(float(r["evidence_count"]))
    walk(stats.demand.n_fetched); walk(stats.demand.n_after_dedupe); walk(config.MIN_RELEVANT_POSTINGS)
    if stats.salary.n_disclosed:
        vals += [25.0, 50.0, 75.0]   # percentile vocabulary: 'middle 50%', '25th percentile', 'P75'
    return vals


def unverified_numbers(text: str, allowed: list[float]) -> list[str]:
    bad = []
    for m in _NUM.finditer(text):
        raw, unit = m.group(1), (m.group(2) or "").lower()
        try:
            x = float(raw.replace(",", ""))
        except ValueError:
            continue
        if unit == "k":
            x *= 1_000
        elif unit in {"lpa", "lakh", "l"}:
            x *= 100_000
        elif unit == "m":
            x *= 1_000_000
        if x <= 10 and unit != "%":          # small counts like 'top 5', '3 sentences'
            continue
        if 1990 <= x <= 2100 and not unit:   # years
            continue
        ok = any(abs(x - a) <= max(0.015 * abs(a), 0.6 if unit == "%" else 0.5) for a in allowed)
        if unit == "k" or unit in {"lpa", "lakh", "l", "m"}:   # rounded money: allow 5% tolerance
            ok = ok or any(a > 0 and abs(x - a) / a <= 0.05 for a in allowed)
        if not ok:
            bad.append(m.group(0).strip())
    return bad


# ------------------------------------------------------------------ write
def write_brief(state: ScoutState) -> dict:
    stats = state["stats"]
    attempts = state.get("brief_attempts", 0) + 1
    if stats.demand.n_analysed == 0:
        return {"brief_draft": None, "brief_attempts": attempts}
    req = state["request"]
    refs = stat_refs(stats)
    payload = {
        "role": req.role, "location": req.location, "seniority": req.seniority,
        "currency": stats.salary.currency, "salary_period": "year",
        "available_stat_refs": {k: v["value"] for k, v in refs.items()},
        "evidence_counts": {k: v["evidence_count"] for k, v in refs.items()},
        "top_skills": [s.skill for s in stats.skills],
        "skill_basis": (f"Skill counts are market-wide: how many of all {stats.skill_base} {req.role} postings in the market "
                        f"mention the skill anywhere in the full description. Share = count / {stats.skill_base}. "
                        f"Phrase it like 'SQL appears in 48% of the {stats.skill_base} {req.role} postings'."
                        if stats.skill_basis == "market" else
                        "Skill counts come from short description snippets of the analysed postings and undercount; say so."),
        "outlook_baseline": stats.outlook.model_dump(),
        "search_was_broadened": stats.broadened,
        "salary_notes": stats.salary.notes,
        "assumptions": state.get("assumptions", []),
        "common_titles": _common_titles(state),
    }
    errs = state.get("validation_errors") or []
    feedback = ("\nYour previous draft had these problems. Fix all of them:\n- " + "\n- ".join(errs)) if errs else ""
    draft, err = safe_structured(BriefDraft, prompts.BRIEF.format(feedback=feedback),
                                 json.dumps(payload, ensure_ascii=False, default=str), kind="primary")
    out: dict[str, Any] = {"brief_draft": draft, "brief_attempts": attempts}
    if err:
        out["run_notes"] = [f"Brief writer failed on attempt {attempts}: {err[:200]}"]
    return out


def _common_titles(state: ScoutState) -> list[str]:
    from collections import Counter
    by_id = {p.id: p for p in state.get("postings", [])}
    titles = [by_id[i].title for i in state.get("relevant_ids", []) if i in by_id]
    c = Counter(titles)
    # Also count the core title once seniority/specialisation words are stripped, so 'Senior Software Engineer'
    # and 'Software Engineer III' both vote for 'Software Engineer'.
    core = Counter()
    seniority = re.compile(r"\b(senior|sr\.?|junior|jr\.?|lead|principal|staff|associate|entry[- ]level|[ivx]{1,3}|\d)\b", re.I)
    for t in titles:
        base = re.split(r"\s[-–|(,/]\s?|\(", t)[0]
        base = re.sub(r"\s+", " ", seniority.sub("", base)).strip(" -,")
        if base:
            core[base.title()] += 1
    return [f"{t} ({n})" for t, n in core.most_common(5)] + [f"{t} ({n}, exact)" for t, n in c.most_common(5)]


# ------------------------------------------------------------------ validate + assemble
def check_draft(draft: BriefDraft, stats: MarketStats) -> list[str]:
    refs = stat_refs(stats)
    allowed = _allowed_numbers(refs, stats)
    errors: list[str] = []
    for i, ins in enumerate(draft.insights):
        if not _resolve(ins.stat_ref, refs):
            errors.append(f"Insight {i + 1} cites unknown stat_ref '{ins.stat_ref}'. Use one of available_stat_refs.")
        bad = unverified_numbers(ins.statement, allowed)
        if bad:
            errors.append(f"Insight {i + 1} contains numbers not in the stats: {bad}.")
    bad = unverified_numbers(draft.summary, allowed)
    if bad:
        errors.append(f"Summary contains numbers not in the stats: {bad}.")
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", draft.summary.strip()) if s]
    if not 1 <= len(sentences) <= 4:
        errors.append(f"Summary must be 2-3 sentences (got {len(sentences)}).")
    top = {s.skill.lower() for s in stats.skills}
    if top and len([s for s in draft.lead_skills if s.lower() in top]) < min(3, len(top)):
        errors.append("lead_skills must be chosen from top_skills (at least 3).")
    if len(draft.insights) < 3:
        errors.append("Give at least 4 insights.")
    return errors


def validate_brief(state: ScoutState) -> dict:
    draft = state.get("brief_draft")
    stats = state["stats"]
    if draft is None:
        if stats.demand.n_analysed > 0 and state.get("brief_attempts", 0) < config.MAX_BRIEF_ATTEMPTS:
            return {"validation_errors": ["The previous attempt failed to produce a valid brief. Follow the schema."]}
        return {"brief": build_brief(state, None, []), "validation_errors": []}
    errors = check_draft(draft, stats)
    if errors and state.get("brief_attempts", 0) < config.MAX_BRIEF_ATTEMPTS:
        return {"validation_errors": errors, "run_notes": [f"Brief validation found {len(errors)} problem(s); asking the writer to fix them."]}
    return {"brief": build_brief(state, draft, errors), "validation_errors": []}


def route_validation(state: ScoutState) -> str:
    return "render" if state.get("brief") is not None else "write_brief"


def build_brief(state: ScoutState, draft: BriefDraft | None, residual_errors: list[str]) -> MarketBrief:
    req = state["request"]
    stats: MarketStats = state["stats"]
    refs = stat_refs(stats)
    allowed = _allowed_numbers(refs, stats)
    by_id = {p.id: p for p in state.get("postings", [])}
    notes = list(state.get("run_notes", []))
    caveats = [
        "Job postings show employer demand only; there is no candidate-supply data, so the outlook is a demand-side proxy.",
        (f"Skill shares are market-wide Adzuna full-text counts over {stats.skill_base} postings with this title; only "
         "candidate skills (from posting text plus a model-suggested list) were measured, so a rare skill may be missing."
         if stats.skill_basis == "market" else
         "Adzuna returns description snippets (~500 characters), so skill counts likely understate how often skills are required."),
        "Salary statistics use employer-stated pay only; job-board salary estimates are excluded.",
    ] + stats.salary.notes

    insights: list[Insight] = []
    dropped = 0
    if draft:
        for ins in draft.insights:
            ref = _resolve(ins.stat_ref, refs)
            if not ref or unverified_numbers(ins.statement, allowed):
                dropped += 1
                continue
            r = refs[ref]
            conf, why = confidence_for(ref, r["evidence_count"], stats)
            insights.append(Insight(statement=ins.statement, dimension=ins.dimension, confidence=conf,
                                    evidence_count=r["evidence_count"], evidence_ids=r["evidence_ids"], stat_ref=ref))
    if dropped:
        notes.append(f"Dropped {dropped} insight(s) that failed validation after {config.MAX_BRIEF_ATTEMPTS} attempts.")

    s = stats.salary
    band = None
    band_note = None
    if s.n_disclosed >= config.MIN_SALARIES_FOR_BAND and s.p25 and s.p75:
        band = SalaryBand(low=s.p25, high=s.p75, currency=s.currency,
                          basis=f"middle 50% (P25-P75) of {s.n_disclosed} employer-stated salaries, annualised")
    else:
        band_note = f"Not enough employer-stated salaries for a band ({s.n_disclosed} found; need {config.MIN_SALARIES_FOR_BAND})."

    top_names = {sk.skill.lower(): sk.skill for sk in stats.skills}
    if draft:
        lead = [top_names[x.lower()] for x in draft.lead_skills if x.lower() in top_names][:6]
        summary = draft.summary
        if unverified_numbers(summary, allowed):
            summary = _fallback_summary(req, stats)
            notes.append("Writer summary contained unverified numbers; replaced with a generated summary.")
        title = draft.recommended_job_title
        outlook = HiringOutlook(rating=draft.outlook_rating, reason=draft.outlook_reason,
                                baseline_rating=stats.outlook.baseline_rating, signals=stats.outlook.signals)
    else:
        lead = [sk.skill for sk in stats.skills[:5]]
        summary = _fallback_summary(req, stats)
        titles = _common_titles(state)
        title = titles[0] if titles else (req.role or "")
        outlook = HiringOutlook(rating=stats.outlook.baseline_rating, reason="; ".join(stats.outlook.reasons) or "Rule-based baseline.",
                                baseline_rating=stats.outlook.baseline_rating, signals=stats.outlook.signals)

    status = "ok" if stats.demand.n_analysed > 0 else "insufficient_data"
    if status == "insufficient_data":
        caveats.insert(0, "No relevant postings were found even after broadening the search; no market statistics could be computed.")

    analysed = [by_id[i] for i in state.get("relevant_ids", []) if i in by_id]
    rel_ids = set(stats.salary.evidence_ids) | {i for sk in stats.skills for i in sk.posting_ids}
    sample = [p for p in analysed if p.id in rel_ids][:10] or analysed[:10]
    d = stats.demand
    key_numbers = {
        "relevant_postings_analysed": d.n_analysed,
        "total_matching_postings_in_market": d.total_market_count,
        "share_posted_last_7_days": d.pct_last_7d,
        "distinct_employers": d.n_distinct_employers,
        "salary_currency": s.currency,
        "salary_median_annual": s.median,
        "salary_p25_annual": s.p25,
        "salary_p75_annual": s.p75,
        "pay_disclosure_share": s.disclosure_share,
        "salaries_used": s.n_disclosed,
        "skill_basis": stats.skill_basis,
        "skill_base_postings": stats.skill_base if stats.skill_basis == "market" else d.n_analysed,
    }
    return MarketBrief(
        role=req.role or "", location=req.location or "", generated_at=datetime.now(timezone.utc), status=status,
        summary=summary, insights=insights,
        recommendations=Recommendations(job_title=title, salary_band=band, salary_band_note=band_note, lead_skills=lead) if status == "ok" else None,
        hiring_outlook=outlook if status == "ok" else None,
        key_numbers=key_numbers, top_skills=stats.skills, top_employers=d.top_employers,
        evidence=[{"id": p.id, "title": p.title, "company": p.company, "location": p.location,
                   "created": p.created.date().isoformat() if p.created else None, "url": p.url} for p in sample],
        run_notes=RunNotes(
            questions_and_answers=state.get("qa_log", []),
            queries_run=state.get("queries_run", []),
            search_retries=state.get("broaden_level", 0),
            postings_fetched=d.n_fetched, postings_after_dedupe=d.n_after_dedupe,
            postings_relevant=d.n_relevant, postings_analysed=d.n_analysed,
            assumptions=state.get("assumptions", []),
            data_caveats=caveats,
            errors=state.get("fetch_errors", []) + residual_errors,
            notes=notes,
        ),
    )


def _fallback_summary(req, stats: MarketStats) -> str:
    d, s = stats.demand, stats.salary
    if d.n_analysed == 0:
        return f"We could not find enough relevant postings for {req.role} in {req.location} to describe the market."
    pay = (f" Employer-stated pay has a median of {s.currency} {s.median:,.0f} a year." if s.median else
           " Too few postings state pay to estimate a salary range.")
    return (f"We analysed {d.n_analysed} relevant {req.role} postings in {req.location} from {d.n_distinct_employers} employers."
            f"{pay}")
