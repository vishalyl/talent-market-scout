"""Market-wide skill demand from Adzuna full-text counts.

Problem: the Adzuna API returns only the first ~500 characters of each description, which is
mostly company boilerplate, so skills extracted from snippets badly undercount (SQL appeared in
2 of 41 Data Analyst postings). Adzuna's search, however, runs over the FULL description.

Method: for each candidate skill, one count query = postings whose title matches the role AND whose
full text contains the skill phrase, divided by postings whose title matches the role. The LLM may
only *propose* candidate skills; every count and share comes from Adzuna. Skills the candidates miss
are simply not measured (noted as a caveat).
"""
from __future__ import annotations

import re
from typing import Any

from scout.schemas import Posting, SkillStat

MAX_CANDIDATES = 12    # one Adzuna call each (+1 base); keeps a run well inside the free tier's per-minute limit
MIN_BASE = 15          # below this the shares are too noisy; keep the snippet counts instead


def clean_candidates(names: list[str], limit: int = MAX_CANDIDATES) -> list[str]:
    """Dedupe case-insensitively, drop 1-2 letter names ('R', 'Go', 'C' match too much text), cap the list."""
    out: list[str] = []
    seen: set[str] = set()
    for n in names:
        n = re.sub(r"\s+", " ", (n or "")).strip(" ,-").rstrip(".")   # keep a leading dot: '.NET'
        key = n.lower()
        if len(n) <= 2 or key in seen or len(n) > 40:
            continue
        seen.add(key)
        out.append(n)
        if len(out) >= limit:
            break
    return out


def mentions(text: str, skill: str) -> bool:
    return re.search(rf"(?<![\w+#]){re.escape(skill.lower())}(?![\w+#])", text.lower()) is not None


def measure(client: Any, title: str, where: str, country: str, days: int,
            candidates: list[str], relevant: list[Posting]) -> tuple[int, list[SkillStat], list[str]]:
    """Return (base count, skill stats sorted by share, errors). Empty stats if the base is too small."""
    errors: list[str] = []
    try:
        base = client.count(title, where, country, max_days_old=days)
    except Exception as e:  # noqa: BLE001 - never break the run over an optional measurement
        return 0, [], [f"Market skill count failed for the base query: {e}"]
    if base < MIN_BASE:
        return base, [], []
    stats: list[SkillStat] = []
    for skill in candidates:
        try:
            c = client.count(title, where, country, phrase=skill, max_days_old=days)
        except Exception as e:  # noqa: BLE001
            errors.append(f"Market skill count failed for '{skill}': {e}")
            continue
        c = min(c, base)
        if c <= 0:
            continue
        ids = [p.id for p in relevant if mentions(f"{p.title} {p.description}", skill)]
        stats.append(SkillStat(skill=skill, count=c, share=round(c / base, 3), posting_ids=ids))
    stats.sort(key=lambda s: -s.count)
    return base, stats[:15], errors
