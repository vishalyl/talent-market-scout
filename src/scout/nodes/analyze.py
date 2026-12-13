"""Analysis = map (LLM reads each batch of postings in parallel) + reduce (code computes every number).

analyze_batch runs once per Send, in parallel. Its result is appended to state.batch_results
(operator.add reducer). aggregate then merges batches deterministically: skill counting once per
posting, salary normalisation, recency, employers, themes and outlook signals.
"""
from __future__ import annotations

import re

import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from scout import config, prompts
from scout.analysis.dedupe import is_agency, normalize_company, top_employers
from scout.analysis.market_skills import clean_candidates
from scout.analysis.market_skills import measure as measure_market_skills
from scout.tools.adzuna import get_client
from scout.analysis.outlook import compute_outlook
from scout.analysis.salary import SalaryRecord, compute_salary_stats
from scout.analysis.skills import count_skills, unknown_skills
from scout.llm import safe_structured
from scout.schemas import (
    BatchExtraction,
    BatchResult,
    DemandStats,
    MarketStats,
    Posting,
    PostingExtraction,
    ThemeStat,
)
from scout.state import BatchInput, ScoutState


# ------------------------------------------------------------------ map
def _posting_block(p: Posting) -> str:
    pay = ""
    # Never show job-board *estimates* to the extractor: it would copy them back as if the ad stated them.
    if (p.salary_min or p.salary_max) and not p.salary_is_predicted:
        pay = f" | employer-stated pay: {p.salary_min}-{p.salary_max}"
    return f"[id={p.id}] {p.title} | {p.company or 'unknown company'} | {p.location}{pay}\n{p.description[:700]}"


def analyze_batch(inp: BatchInput) -> dict:
    postings = inp["postings"]
    req = inp["request"]
    system = prompts.EXTRACT.format(role=req.role, seniority=req.seniority, location=req.location)
    user = "\n\n".join(_posting_block(p) for p in postings)
    res, err = safe_structured(BatchExtraction, system, user, kind="extraction")
    if res is None:
        return {"batch_results": [BatchResult(batch_id=inp["batch_id"], error=err or "unknown error")]}
    valid_ids = {p.id for p in postings}
    seen: set[str] = set()
    items: list[PostingExtraction] = []
    for it in res.items:
        if it.posting_id in valid_ids and it.posting_id not in seen:   # drop invented / duplicate ids
            seen.add(it.posting_id)
            items.append(it)
    themes = []
    for t in res.themes[:5]:
        ids = [i for i in dict.fromkeys(t.posting_ids) if i in valid_ids]
        if len(ids) >= 2:
            t.posting_ids = ids
            themes.append(t)
    missing = len(valid_ids) - len(items)
    return {"batch_results": [BatchResult(batch_id=inp["batch_id"], items=items, themes=themes,
                                          error=f"{missing} postings not returned by extractor" if missing else None)]}


def _verbatim_pay(text: str | None, description: str) -> str | None:
    """Keep an extracted pay phrase only if it really appears in the posting text (guards against hallucination)."""
    if not text:
        return None
    norm = lambda x: re.sub(r"\s+", " ", x).strip().lower()
    return text if norm(text) in norm(description) else None


# ------------------------------------------------------------------ reduce helpers
class SkillMap(BaseModel):
    class Entry(BaseModel):
        raw: str
        canonical: str
    items: list[Entry] = Field(default_factory=list)


class SkillCandidates(BaseModel):
    keep: list[str] = Field(default_factory=list, description="Genuine hard skills/certifications from the snippet list.")
    add: list[str] = Field(default_factory=list, description="8-12 MORE hard skills/tools/certifications this role commonly requires, not already in keep.")
    rejected: list[str] = Field(default_factory=list, description="Snippet items dropped as noise (perks, the profession itself, soft skills).")

    @property
    def skills(self) -> list[str]:
        return self.keep + self.add


class ThemeGroups(BaseModel):
    class Group(BaseModel):
        label: str
        members: list[str]
    groups: list[Group] = Field(default_factory=list)


def _pct(n: int, d: int) -> float:
    return round(n / d, 3) if d else 0.0


def merge_themes(results: list[BatchResult], relevant: set[str]) -> tuple[list[ThemeStat], list[str]]:
    by_label: dict[str, set[str]] = defaultdict(set)
    for r in results:
        for t in r.themes:
            by_label[t.label.strip()].update(i for i in t.posting_ids if i in relevant)
    notes: list[str] = []
    labels = list(by_label)
    if len(labels) > 1 and len(results) > 1:
        groups, err = safe_structured(ThemeGroups, prompts.THEME_MERGE, json.dumps(labels, ensure_ascii=False), kind="extraction")
        if groups:
            merged: dict[str, set[str]] = defaultdict(set)
            assigned: set[str] = set()
            for g in groups.groups:
                for m in g.members:
                    if m in by_label and m not in assigned:
                        merged[g.label].update(by_label[m]); assigned.add(m)
            for l in labels:
                if l not in assigned:
                    merged[l].update(by_label[l])
            by_label = merged
        elif err:
            notes.append("Theme merge LLM failed; themes kept per batch label.")
    n = max(len(relevant), 1)
    min_count = 3 if len(relevant) >= 30 else 2
    stats = [ThemeStat(label=l, count=len(ids), share=_pct(len(ids), n), posting_ids=sorted(ids))
             for l, ids in by_label.items() if len(ids) >= min_count]
    stats.sort(key=lambda t: -t.count)
    return stats[:6], notes


# ------------------------------------------------------------------ reduce
def aggregate(state: ScoutState) -> dict:
    req = state["request"]
    plan = state["plan"]
    notes: list[str] = []
    by_id = {p.id: p for p in state.get("postings", [])}
    results = sorted(state.get("batch_results", []), key=lambda r: r.batch_id)
    tr = state.get("title_relevance", {})
    candidate_ids = [i for i in state.get("relevant_ids", []) if i in by_id][: config.MAX_ANALYSED_POSTINGS]

    extraction: dict[str, PostingExtraction] = {}
    failed_batches = 0
    for r in results:
        for it in r.items:
            extraction[it.posting_id] = it
        if r.error and not r.items:
            failed_batches += 1
            notes.append(f"Batch {r.batch_id} extraction failed ({r.error[:120]}); those postings counted by title only, without skills.")

    # Relevance: the title classifier (one focused call over unique titles) is authoritative for clear
    # titles; the per-posting extractor only decides the borderline ones. Bulk extractors were measured to be
    # inconsistent on relevance (rejecting postings titled exactly 'Data Analyst'), so they never veto a clear title.
    relevant: list[Posting] = []
    for i in candidate_ids:
        p = by_id[i]
        verdict = tr.get(p.title, "borderline")
        ex = extraction.get(i)
        if verdict == "relevant" or (verdict == "borderline" and ex is not None and ex.is_relevant):
            relevant.append(p)
    rel_ids = {p.id for p in relevant}
    n = len(relevant)
    if len(candidate_ids) - n:
        notes.append(f"{len(candidate_ids) - n} of {len(candidate_ids)} candidate postings were borderline titles judged not relevant; excluded.")
    if len(state.get("relevant_ids", [])) > config.MAX_ANALYSED_POSTINGS:
        notes.append(f"Analysed the {config.MAX_ANALYSED_POSTINGS} most relevant/recent of {len(state['relevant_ids'])} candidate postings (cost cap).")

    # ---- skills (counted once per posting, variants merged)
    per_posting = {i: extraction[i].skills for i in rel_ids if i in extraction}
    all_raw = [s for v in per_posting.values() for s in v]
    extra_map: dict[str, str] = {}
    unk = unknown_skills(all_raw)
    if len(unk) >= 3:
        res, err = safe_structured(SkillMap, prompts.SKILL_CANON, json.dumps(unk[:300], ensure_ascii=False), kind="extraction")
        if res:
            extra_map = {e.raw.lower(): e.canonical for e in res.items if e.canonical.strip()}
        elif err:
            notes.append("Skill-name normalisation LLM failed; used the built-in alias map only.")
    skills = count_skills(per_posting, n, extra_map=extra_map, top_n=15)
    snippet_skills = skills
    skill_basis, skill_base = "snippets", 0
    market_floor = 0
    if n:
        seen_in_snippets = [s.skill for s in skills[:12]]
        cand, _ = safe_structured(SkillCandidates, prompts.SKILL_CANDIDATES.format(
            role=req.role, seniority=req.seniority, location=req.location),
            "Skills seen in snippets: " + json.dumps(seen_in_snippets, ensure_ascii=False), kind="primary")
        # The LLM filters the snippet noise; fall back to the snippet list only if the call failed.
        names = clean_candidates(cand.skills if cand and cand.skills else seen_in_snippets)
        title = (plan.title_variants[0] if plan.title_variants else req.role) or ""
        base, market, errs = measure_market_skills(get_client(), title.lower(), plan.where, plan.country_code,
                                                   plan.max_days_old, names, relevant)
        notes += errs[:3]
        if base > state.get("total_market_count", 0):
            # The title-only count for the main title is the most direct market size; it also covers runs where
            # the main search query failed (e.g. Adzuna 503) and only narrower variants returned counts.
            market_floor = base
        if market:
            skills, skill_basis, skill_base = market, "market", base
            notes.append(f"Skill demand measured market-wide: {len(names)} candidate skills counted against all "
                         f"{base} '{title}' postings via Adzuna full-text search (snippets alone undercount).")
        elif base:
            notes.append(f"Only {base} postings for the market-wide skill count; skills come from snippets.")

    # ---- salary
    currency = config.COUNTRY_CURRENCY.get(plan.country_code, "USD")
    if req.currency and req.currency.upper() != currency:
        notes.append(f"Pay requested in {req.currency.upper()}; reported in the market currency {currency} (no FX conversion applied).")
    records = [
        SalaryRecord(
            posting_id=p.id, salary_min=p.salary_min, salary_max=p.salary_max, is_predicted=p.salary_is_predicted,
            period_hint=(extraction[p.id].salary_period_hint if p.id in extraction else "unknown"),
            text=_verbatim_pay(extraction[p.id].salary_in_text, p.description) if p.id in extraction else None,
        )
        for p in relevant
    ]
    salary = compute_salary_stats(records, currency, n)

    # ---- demand
    now = datetime.now(timezone.utc)
    ages = [(now - (p.created if p.created.tzinfo else p.created.replace(tzinfo=timezone.utc))).total_seconds() / 86400
            for p in relevant if p.created]
    emps = top_employers(relevant, top_n=10)
    n_with_company = sum(1 for p in relevant if normalize_company(p.company))
    top5 = sum(e.count for e in emps[:5])
    agency = sum(1 for p in relevant if is_agency(p.company))
    modes = Counter((extraction[p.id].work_mode if p.id in extraction else None) or "unspecified" for p in relevant)
    demand = DemandStats(
        n_fetched=state.get("n_fetched_raw", 0),
        n_after_dedupe=len(by_id),
        n_location_dropped=state.get("n_location_dropped", 0),
        n_relevant=n,
        n_analysed=n,
        total_market_count=max(state.get("total_market_count", 0), market_floor),
        pct_last_7d=_pct(sum(1 for a in ages if a <= 7), len(ages)),
        pct_last_30d=_pct(sum(1 for a in ages if a <= 30), len(ages)),
        median_age_days=round(statistics.median(ages), 1) if ages else None,
        n_distinct_employers=len({normalize_company(p.company) for p in relevant if normalize_company(p.company)}),
        top_employers=emps,
        top5_employer_share=_pct(top5, n_with_company),
        agency_share=_pct(agency, n),
        work_mode_counts=dict(modes),
    )

    themes, tnotes = merge_themes(results, rel_ids)
    notes += tnotes
    outlook = compute_outlook(demand, salary, skills)
    stats = MarketStats(demand=demand, salary=salary, skills=skills, skill_basis=skill_basis, skill_base=skill_base,
                        snippet_skills=snippet_skills, themes=themes, outlook=outlook,
                        broadened=state.get("broaden_level", 0) > 0)
    notes.append(f"Analysed {n} relevant postings: {salary.n_disclosed} with employer-stated pay, {len(skills)} top skills, {len(themes)} themes.")
    return {"stats": stats, "run_notes": notes}
