"""All Pydantic models used by the agent.

Three families:
  * inputs/plans the LLM produces (HiringRequest, ClarityAssessment, SearchPlan)
  * data the code produces (Posting, *Stats) - never written by the LLM
  * the brief: an LLM-owned draft (BriefDraft) and the final, code-assembled MarketBrief
"""
from __future__ import annotations

import types
import typing
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

Seniority = Literal["intern", "junior", "mid", "senior", "lead", "any"]
WorkMode = Literal["remote", "hybrid", "onsite", "any"]
Period = Literal["hour", "day", "week", "month", "year", "unknown"]
Confidence = Literal["High", "Medium", "Low"]
OutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]


def _literal_values(ann: Any) -> tuple | None:
    """Allowed values if the annotation is a Literal (or Optional[Literal]), else None."""
    if typing.get_origin(ann) is Literal:
        return typing.get_args(ann)
    if typing.get_origin(ann) in (typing.Union, types.UnionType):
        for a in typing.get_args(ann):
            vals = _literal_values(a)
            if vals:
                return vals
    return None


def _is_list(ann: Any) -> bool:
    return typing.get_origin(ann) is list or (
        typing.get_origin(ann) in (typing.Union, types.UnionType) and any(typing.get_origin(a) is list for a in typing.get_args(ann))
    )


class Lenient(BaseModel):
    """Base for models the LLM fills in. Real model output is messy: lists come back as null and enums
    as near-misses ('day shift', 'Remote'). Instead of failing a whole batch, coerce: null list -> [],
    case-insensitive enum match, otherwise the field default."""

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        for name, f in cls.model_fields.items():
            if name not in data:
                continue
            v = data[name]
            if v is None and _is_list(f.annotation):
                data[name] = []
                continue
            allowed = _literal_values(f.annotation)
            if allowed and v is not None and v not in allowed:
                match = next((a for a in allowed if isinstance(v, str) and str(a).lower() == v.strip().lower()), None)
                if match is not None:
                    data[name] = match
                else:
                    data.pop(name)  # fall back to the default
                    if f.is_required():
                        data[name] = allowed[-1]
        return data


# ============================================================ request & clarification
class HiringRequest(Lenient):
    """The hiring request, parsed from free text plus any clarifications."""

    role: str | None = Field(None, description="Job role as the user means it, e.g. 'Software Engineer'. None if not given.")
    location: str | None = Field(None, description="Location as given, e.g. 'Austin, Texas'. None if not given.")
    country_code: str | None = Field(None, description="Adzuna 2-letter lowercase country code inferred from the location, e.g. 'us', 'in', 'gb'.")
    seniority: Seniority = Field("any", description="Seniority if stated, else 'any'.")
    work_mode: WorkMode = Field("any", description="remote / hybrid / onsite if stated, else 'any'.")
    currency: str | None = Field(None, description="ISO currency the user wants pay reported in, only if they stated one.")
    extra: str | None = Field(None, description="Any other useful detail (industry, must-have skill...).")


class ClarifyingQuestion(Lenient):
    question: str = Field(description="One short, specific question.")
    options: list[str] = Field(default_factory=list, description="2-5 likely answers the user can pick from.")


class ClarityAssessment(Lenient):
    is_clear: bool = Field(description="True if a useful job search can be run without asking anything.")
    ambiguities: list[str] = Field(default_factory=list, description="What is ambiguous and why it changes the search.")
    questions: list[ClarifyingQuestion] = Field(default_factory=list, description="1-3 questions, only when not clear. Never more than 3.")
    assumptions_if_unanswered: list[str] = Field(default_factory=list, description="What we would assume if the user cannot answer.")


class QA(BaseModel):
    question: str
    answer: str


# ============================================================ search
class SearchPlan(Lenient):
    title_variants: list[str] = Field(description="2-5 job titles as employers write them, most common first.")
    where: str = Field(description="Location string for the jobs API, e.g. 'Austin', 'Texas', 'Bangalore'.")
    country_code: str = Field(description="Adzuna country code, e.g. 'us'.")
    max_days_old: int = Field(30, description="Only postings newer than this (days).")
    target_postings: int = Field(100, description="How many postings to aim for (50-200).")
    area_keywords: list[str] = Field(default_factory=list, description="Place names a relevant posting's location must contain (e.g. ['Texas']). Empty = no filter.")
    include_remote: bool = Field(False, description="Keep remote postings even if their location is elsewhere.")
    exclude_terms: list[str] = Field(default_factory=list, description="Words that mark irrelevant postings (e.g. 'civil' for software).")
    rationale: str = Field("", description="One line on why these titles and location.")


class Posting(BaseModel):
    """A job posting normalised from the jobs API. Produced by code only."""

    id: str
    title: str
    company: str | None = None
    location: str = ""
    area: list[str] = Field(default_factory=list)
    created: datetime | None = None
    description: str = ""
    url: str = ""
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    contract_time: str | None = None
    contract_type: str | None = None
    category: str | None = None
    source: str = "adzuna"
    source_query: str = ""


# ============================================================ LLM extraction (map step)
class PostingExtraction(Lenient):
    posting_id: str = Field(description="Copy the id exactly as given.")
    is_relevant: bool = Field(description="Does this posting match the requested role (and seniority, if specified)?")
    skills: list[str] = Field(default_factory=list, description="Skills/tools explicitly mentioned. Do not infer from the title.")
    seniority: Seniority | None = None
    work_mode: WorkMode | None = None
    salary_period_hint: Period = Field("unknown", description="Pay period if the text says it (per hour, per month, per annum).")
    salary_in_text: str | None = Field(None, description="Verbatim pay phrase from the text, e.g. '$25-30/hr', 'Rs 6-8 LPA'.")


class Theme(Lenient):
    label: str = Field(description="A short recurring requirement or perk, e.g. 'rotational night shifts'.")
    posting_ids: list[str] = Field(description="Ids of postings in this batch that mention it.")


class BatchExtraction(Lenient):
    items: list[PostingExtraction]
    themes: list[Theme] = Field(default_factory=list, description="Up to 5 recurring themes in this batch.")


class BatchResult(BaseModel):
    """What one analyze_batch branch writes to state."""

    batch_id: int
    items: list[PostingExtraction] = Field(default_factory=list)
    themes: list[Theme] = Field(default_factory=list)
    error: str | None = None


# ============================================================ deterministic stats (reduce step)
class SalaryStats(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    n_postings: int = 0                 # relevant postings considered
    n_disclosed: int = 0                # postings with employer-stated pay used in stats
    disclosure_share: float = 0.0       # n_disclosed / n_postings
    n_predicted_excluded: int = 0       # Adzuna-estimated salaries we ignored
    n_from_text: int = 0                # pay parsed from description text
    n_period_converted: int = 0         # hourly/daily/monthly converted to annual
    n_outliers_dropped: int = 0
    n_other_currency_dropped: int = 0
    p25: float | None = None
    median: float | None = None
    p75: float | None = None
    min: float | None = None
    max: float | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class SkillStat(BaseModel):
    skill: str
    count: int
    share: float
    posting_ids: list[str] = Field(default_factory=list)


class EmployerStat(BaseModel):
    name: str
    count: int
    is_agency: bool = False


class ThemeStat(BaseModel):
    label: str
    count: int
    share: float
    posting_ids: list[str] = Field(default_factory=list)


class DemandStats(BaseModel):
    n_fetched: int = 0
    n_after_dedupe: int = 0
    n_location_dropped: int = 0
    n_relevant: int = 0
    n_analysed: int = 0
    total_market_count: int = 0          # Adzuna's "count" for the best query
    pct_last_7d: float = 0.0
    pct_last_30d: float = 0.0
    median_age_days: float | None = None
    n_distinct_employers: int = 0
    top_employers: list[EmployerStat] = Field(default_factory=list)
    top5_employer_share: float = 0.0
    agency_share: float = 0.0
    work_mode_counts: dict[str, int] = Field(default_factory=dict)


class OutlookSignals(BaseModel):
    baseline_rating: OutlookRating
    reasons: list[str]
    signals: dict[str, float | int | None]


class MarketStats(BaseModel):
    demand: DemandStats
    salary: SalaryStats
    skills: list[SkillStat] = Field(default_factory=list)
    # "market": counts are Adzuna full-text matches across all postings with this title (share = count / skill_base);
    # "snippets": counts from the ~500-char snippets of the analysed postings (share = count / analysed).
    skill_basis: Literal["market", "snippets"] = "snippets"
    skill_base: int = 0
    snippet_skills: list[SkillStat] = Field(default_factory=list)
    themes: list[ThemeStat] = Field(default_factory=list)
    outlook: OutlookSignals
    broadened: bool = False


# ============================================================ brief
class InsightDraft(Lenient):
    statement: str = Field(description="One specific finding, quoting numbers only from the stats provided.")
    dimension: Literal["demand", "compensation", "skills", "other"]
    stat_ref: str = Field(description="The stats key this finding rests on, e.g. 'salary.median', 'skills:SQL', 'demand.pct_last_7d', 'themes:night shifts'.")


class BriefDraft(Lenient):
    """The part of the brief the LLM writes. Numbers/evidence are filled by code afterwards."""

    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightDraft] = Field(description="4-7 insights covering demand, compensation and skills.")
    recommended_job_title: str
    lead_skills: list[str] = Field(description="3-6 skills, chosen only from the top skills list provided.")
    outlook_rating: OutlookRating
    outlook_reason: str = Field(description="One line, citing the signals.")


class Insight(BaseModel):
    statement: str
    dimension: Literal["demand", "compensation", "skills", "other"]
    confidence: Confidence
    evidence_count: int
    evidence_ids: list[str] = Field(default_factory=list)
    stat_ref: str


class SalaryBand(BaseModel):
    low: float
    high: float
    currency: str
    period: Literal["year"] = "year"
    basis: str


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand | None
    salary_band_note: str | None = None
    lead_skills: list[str]


class HiringOutlook(BaseModel):
    rating: OutlookRating
    reason: str
    baseline_rating: OutlookRating
    signals: dict[str, float | int | None] = Field(default_factory=dict)


class RunNotes(BaseModel):
    questions_and_answers: list[QA] = Field(default_factory=list)
    queries_run: list[str] = Field(default_factory=list)
    search_retries: int = 0
    postings_fetched: int = 0
    postings_after_dedupe: int = 0
    postings_relevant: int = 0
    postings_analysed: int = 0
    assumptions: list[str] = Field(default_factory=list)
    data_caveats: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: datetime
    status: Literal["ok", "insufficient_data", "unsupported_market"] = "ok"
    summary: str
    insights: list[Insight] = Field(default_factory=list)
    recommendations: Recommendations | None = None
    hiring_outlook: HiringOutlook | None = None
    key_numbers: dict[str, float | int | str | None] = Field(default_factory=dict)
    top_skills: list[SkillStat] = Field(default_factory=list)
    top_employers: list[EmployerStat] = Field(default_factory=list)
    evidence: list[dict] = Field(default_factory=list)   # sample postings: id, title, company, url
    run_notes: RunNotes
