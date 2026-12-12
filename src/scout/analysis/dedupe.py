"""Posting de-duplication, company normalisation and agency detection (no LLM)."""
from __future__ import annotations

import re
from collections import Counter

from scout.schemas import EmployerStat, Posting

_LEGAL = [
    "pvt ltd", "pvt. ltd.", "private limited", "ltd", "limited", "inc", "llc", "llp", "corp", "corporation",
    "co", "plc", "gmbh", "s.a.", "sa", "pte", "india",
]
_LEGAL_RE = re.compile(
    r"(?:[\s,]+(?:" + "|".join(re.escape(x) for x in sorted(_LEGAL, key=len, reverse=True)) + r")\.?)+\s*$",
    re.IGNORECASE,
)

_SENIORITY = {"senior", "sr", "junior", "jr", "lead", "principal", "staff", "i", "ii", "iii", "iv"}
_SENIORITY_PHRASES = ["entry level", "mid level", "entry-level", "mid-level"]


def display_company(name: str | None) -> str:
    if not name:
        return ""
    s = re.sub(r"\s+", " ", name.strip())
    prev = None
    while prev != s:
        prev = s
        s = _LEGAL_RE.sub("", s).strip(" ,.-–—|")
    return s or name.strip()


def normalize_company(name: str | None) -> str:
    if not name:
        return ""
    s = display_company(name).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_title(title: str | None) -> str:
    s = (title or "").lower()
    s = re.sub(r"[\(\[\{][^\)\]\}]*[\)\]\}]", " ", s)
    for ph in _SENIORITY_PHRASES:
        s = s.replace(ph, " ")
    s = re.sub(r"[^\w\s]", " ", s)
    toks = [t for t in s.split() if t not in _SENIORITY]
    return " ".join(toks)


def _loc_token(location: str | None) -> str:
    toks = re.split(r"[\s,]+", (location or "").strip().lower())
    return toks[0] if toks and toks[0] else ""


def fingerprint(p: Posting) -> str:
    return f"{normalize_title(p.title)}|{normalize_company(p.company)}|{_loc_token(p.location)}"


def _desc_key(p: Posting) -> str:
    s = re.sub(r"[^\w\s]", " ", (p.description or "").lower())
    return re.sub(r"\s+", " ", s).strip()[:200]


def _coerce(items) -> list[Posting]:
    out = []
    for it in items or []:
        out.append(it if isinstance(it, Posting) else Posting.model_validate(it))
    return out


def merge_postings(existing: list[Posting] | None, new: list[Posting] | None) -> list[Posting]:
    """LangGraph reducer: existing first, drop duplicates among new by id/fingerprint/description."""
    result = _coerce(existing)
    ids: set[str] = set()
    fps: set[str] = set()
    descs: set[tuple[str, str]] = set()

    def register(p: Posting) -> None:
        ids.add(p.id)
        fps.add(fingerprint(p))
        d = _desc_key(p)
        if d:
            descs.add((normalize_company(p.company), d))

    for p in result:
        register(p)
    for p in _coerce(new):
        d = _desc_key(p)
        if p.id in ids or fingerprint(p) in fps or (d and (normalize_company(p.company), d) in descs):
            continue
        result.append(p)
        register(p)
    return result


AGENCY_KEYWORDS: list[str] = [
    "randstad", "adecco", "manpower", "manpowergroup", "robert half", "teksystems", "kforce", "hays",
    "kelly services", "allegis", "aerotek", "insight global", "apex systems", "michael page", "page personnel",
    "reed", "harvey nash", "spectraforce", "cybercoders", "beacon hill", "collabera", "staffmark", "volt",
    "judge group", "experis", "robert walters", "hudson", "kelly", "talent solutions", "staffing",
    "recruitment", "recruiting", "recruiters", "placement", "headhunters",
]
_AGENCY_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(k) for k in sorted(AGENCY_KEYWORDS, key=len, reverse=True)) + r")(?!\w)",
    re.IGNORECASE,
)


def is_agency(company: str | None) -> bool:
    return bool(company and _AGENCY_RE.search(company))


def top_employers(postings: list[Posting], top_n: int = 10) -> list[EmployerStat]:
    counts: Counter[str] = Counter()
    names: dict[str, Counter[str]] = {}
    for p in postings or []:
        key = normalize_company(p.company)
        if not key:
            continue
        counts[key] += 1
        names.setdefault(key, Counter())[display_company(p.company)] += 1
    rows = []
    for key, n in counts.items():
        # most common display name; ties -> first seen order via Counter
        name = names[key].most_common(1)[0][0]
        rows.append(EmployerStat(name=name, count=n, is_agency=is_agency(name)))
    rows.sort(key=lambda r: (-r.count, r.name.lower()))
    return rows[:top_n]
