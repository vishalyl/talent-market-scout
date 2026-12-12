"""Deterministic salary analysis: parse pay text, normalise to annual, compute robust stats.

Pure standard library; no LLM calls. Employer-stated pay only (Adzuna estimates are excluded
unless the posting text itself states a figure).
"""
from __future__ import annotations

import re
import statistics
from dataclasses import dataclass

from scout.config import MIN_SALARIES_FOR_BAND
from scout.schemas import SalaryStats

PERIOD_MULTIPLIER: dict[str, int] = {"hour": 2080, "day": 260, "week": 52, "month": 12, "year": 1}

_DOLLAR_CURRENCIES = {"USD", "AUD", "CAD", "NZD", "SGD", "MXN"}
_MIN_ANNUAL, _MAX_ANNUAL, _MAX_ANNUAL_INR = 1_000, 5_000_000, 50_000_000
_IQR_MIN_VALUES = 8

_NUM_RE = re.compile(
    r"(?<![\w.])(\d+(?:,\d+)*(?:\.\d+)?)\s*"
    r"(lpa|lakhs|lakh|lacs|lac|crores|crore|cr|k|l)?(?![a-z])",
    re.IGNORECASE,
)
_SUFFIX_MULT = {"k": 1_000, "l": 100_000, "lac": 100_000, "lacs": 100_000, "lakh": 100_000,
                "lakhs": 100_000, "lpa": 100_000, "cr": 10_000_000, "crore": 10_000_000,
                "crores": 10_000_000}
_CURRENCY_PATTERNS = [
    ("INR", re.compile(r"₹|\brs\b\.?|\binr\b|\blpa\b|\blakhs?\b", re.IGNORECASE)),
    ("GBP", re.compile(r"£|\bgbp\b", re.IGNORECASE)),
    ("EUR", re.compile(r"€|\beur\b", re.IGNORECASE)),
    ("USD", re.compile(r"\$|\busd\b", re.IGNORECASE)),
]
_PERIOD_PATTERNS = [
    ("hour", re.compile(r"/\s*h(?:ou)?r\b|/\s*h\b|per\s+hour|hourly|an\s+hour|\bph\b", re.IGNORECASE)),
    ("day", re.compile(r"/\s*day\b|per\s+day|daily|a\s+day", re.IGNORECASE)),
    ("week", re.compile(r"/\s*w(?:ee)?k\b|per\s+week|weekly|a\s+week", re.IGNORECASE)),
    ("month", re.compile(r"/\s*(?:month|mo)\b|per\s+month|monthly|\bp\.?m\.?(?![a-z])|a\s+month", re.IGNORECASE)),
    ("year", re.compile(r"per\s+annum|\bp\.a\.?|annual|per\s+year|yearly|a\s+year|/\s*y(?:ea)?r\b|\bpa\b", re.IGNORECASE)),
]


@dataclass
class SalaryRecord:
    """One posting's pay information."""

    posting_id: str
    salary_min: float | None
    salary_max: float | None
    is_predicted: bool
    period_hint: str = "unknown"
    text: str | None = None


def parse_salary_text(text: str) -> tuple[float | None, float | None, str, str | None]:
    """Parse a pay phrase into (min, max, period, currency_iso_or_None)."""
    if not text:
        return None, None, "unknown", None
    matches = list(_NUM_RE.finditer(text))[:2]
    if not matches:
        return None, None, "unknown", None

    suffixes = [(m.group(2) or "").lower() for m in matches]
    if len(matches) == 2 and not suffixes[0] and suffixes[1]:
        suffixes[0] = suffixes[1]  # "25-30k", "6-8 LPA": the suffix applies to both ends
    values = [float(m.group(1).replace(",", "")) * _SUFFIX_MULT.get(s, 1) for m, s in zip(matches, suffixes)]
    lo, hi = min(values), max(values)

    currency = next((iso for iso, pat in _CURRENCY_PATTERNS if pat.search(text)), None)
    period = next((p for p, pat in _PERIOD_PATTERNS if pat.search(text)), None)
    if period is None:
        # LPA / lakh / crore are annual figures by convention
        period = "year" if any(s in ("lpa", "lakh", "lakhs", "lac", "lacs", "cr", "crore", "crores") for s in suffixes) else "unknown"
    return lo, hi, period, currency


def detect_period(value: float, currency: str, hint: str = "unknown") -> str:
    """Return the hint if known, else guess the pay period from the magnitude of the value."""
    if hint in PERIOD_MULTIPLIER:
        return hint
    if currency == "INR":
        bounds = (1_000, 10_000, 200_000)
    else:
        bounds = (200, 1_500, 15_000)
    for bound, period in zip(bounds, ("hour", "day", "month")):
        if value < bound:
            return period
    return "year"


def annualise(value: float, period: str) -> float:
    """Convert a per-period amount to annual (unknown periods are treated as annual)."""
    return value * PERIOD_MULTIPLIER.get(period, 1)


def _midpoint(lo: float | None, hi: float | None) -> float | None:
    vals = [v for v in (lo, hi) if v is not None and v > 0]
    return sum(vals) / len(vals) if vals else None


def _currency_compatible(parsed: str | None, expected: str) -> bool:
    if parsed is None or parsed == expected:
        return True
    return parsed == "USD" and expected in _DOLLAR_CURRENCIES  # a bare "$" is any dollar


def _round(x: float | None) -> float | None:
    return None if x is None else float(round(x))


def compute_salary_stats(records: list[SalaryRecord], currency: str, n_postings: int) -> SalaryStats:
    """Compute annual salary statistics from employer-stated pay in `records`."""
    n_predicted = n_other_currency = 0
    # (posting_id, annual value, from_text, original period)
    items: list[tuple[str, float, bool, str]] = []

    for rec in records:
        parsed = parse_salary_text(rec.text) if rec.text else (None, None, "unknown", None)
        text_ok = parsed[0] is not None and parsed[1] is not None
        if rec.is_predicted and not text_ok:
            n_predicted += 1
            continue

        value = None if rec.is_predicted else _midpoint(rec.salary_min, rec.salary_max)
        from_text = False
        period = rec.period_hint
        if value is None and text_ok:
            if not _currency_compatible(parsed[3], currency):
                n_other_currency += 1
                continue
            value = _midpoint(parsed[0], parsed[1])
            from_text = True
            if parsed[2] != "unknown":
                period = parsed[2]
        if value is None:
            continue

        period = detect_period(value, currency, period)
        items.append((rec.posting_id, annualise(value, period), from_text, period))

    upper = _MAX_ANNUAL_INR if currency == "INR" else _MAX_ANNUAL
    kept = [it for it in items if _MIN_ANNUAL <= it[1] <= upper]
    n_outliers = len(items) - len(kept)

    if len(kept) >= _IQR_MIN_VALUES:
        q1, _, q3 = statistics.quantiles([it[1] for it in kept], n=4, method="inclusive")
        iqr = q3 - q1
        lo_fence, hi_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        inliers = [it for it in kept if lo_fence <= it[1] <= hi_fence]
        n_outliers += len(kept) - len(inliers)
        kept = inliers

    values = [it[1] for it in kept]
    p25 = median = p75 = None
    if len(values) >= 2:
        q = statistics.quantiles(values, n=4, method="inclusive")
        p25, median, p75 = q
    elif values:
        p25 = median = p75 = values[0]

    n_converted = sum(1 for it in kept if it[3] != "year")
    n_from_text = sum(1 for it in kept if it[2])
    n_disclosed = len(kept)

    notes: list[str] = []
    if n_converted:
        notes.append(f"{n_converted} hourly/monthly salaries converted to annual (hour x2080, day x260, month x12)")
    if n_predicted:
        notes.append(f"{n_predicted} Adzuna-estimated salaries excluded")
    if n_from_text:
        notes.append(f"{n_from_text} salaries parsed from posting text")
    if n_other_currency:
        notes.append(f"{n_other_currency} salaries in a currency other than {currency} dropped")
    if n_outliers:
        notes.append(f"{n_outliers} outlier salaries dropped")
    if n_disclosed == 0:
        notes.append("No disclosed salaries: no salary band")
    elif n_disclosed < MIN_SALARIES_FOR_BAND:
        notes.append(f"Only {n_disclosed} disclosed salaries: no salary band")

    return SalaryStats(
        currency=currency,
        n_postings=n_postings,
        n_disclosed=n_disclosed,
        disclosure_share=round(n_disclosed / n_postings, 3) if n_postings else 0.0,
        n_predicted_excluded=n_predicted,
        n_from_text=n_from_text,
        n_period_converted=n_converted,
        n_outliers_dropped=n_outliers,
        n_other_currency_dropped=n_other_currency,
        p25=_round(p25),
        median=_round(median),
        p75=_round(p75),
        min=_round(min(values)) if values else None,
        max=_round(max(values)) if values else None,
        evidence_ids=[it[0] for it in kept],
        notes=notes,
    )
