"""Hiring-outlook signals and a transparent rule-based baseline rating.

Honest limitation: job postings are demand-side data only. There is no candidate-supply data,
so the outlook is a proxy built from how much demand there is, how fresh it is, how many
employers compete, and how long postings stay open. The LLM sees these signals and the baseline,
may disagree with a stated reason, and both verdicts are shown in the brief.
"""
from __future__ import annotations

from scout.schemas import DemandStats, OutlookSignals, SalaryStats, SkillStat


def compute_outlook(demand: DemandStats, salary: SalaryStats, skills: list[SkillStat]) -> OutlookSignals:
    n = demand.n_analysed
    market = demand.total_market_count
    stale_share = round(1 - demand.pct_last_30d, 3) if n else None   # open > 30 days (long-open proxy)
    niche_skill_share = None
    if skills and n:
        # share of postings asking for the top skill; low -> fragmented/specialist requirements
        niche_skill_share = round(1 - skills[0].share, 3)

    signals: dict[str, float | int | None] = {
        "postings_analysed": n,
        "total_market_postings": market,
        "distinct_employers": demand.n_distinct_employers,
        "pct_posted_last_7d": demand.pct_last_7d,
        "share_open_over_30d": stale_share,
        "top5_employer_share": demand.top5_employer_share,
        "agency_share": demand.agency_share,
        "pay_disclosure_share": salary.disclosure_share,
    }

    score = 0
    reasons: list[str] = []
    # Demand volume: many open roles and many employers -> competition for the same people
    if market >= 1000 or n >= 150:
        score += 2; reasons.append(f"high demand ({market} matching postings)")
    elif market >= 200 or n >= 50:
        score += 1; reasons.append(f"moderate demand ({market} matching postings)")
    else:
        reasons.append(f"low posting volume ({market} matching postings)")
    if demand.n_distinct_employers >= 30:
        score += 1; reasons.append(f"{demand.n_distinct_employers} employers competing")
    # Freshness: lots of brand-new postings = active hiring right now
    if demand.pct_last_7d >= 0.4:
        score += 1; reasons.append(f"{demand.pct_last_7d:.0%} posted in the last 7 days")
    # Long-open postings suggest roles are hard to fill
    if stale_share is not None and stale_share >= 0.35:
        score += 1; reasons.append(f"{stale_share:.0%} of postings open over 30 days")
    # Heavy agency use is a common sign of a hard-to-fill role
    if demand.agency_share >= 0.3:
        score += 1; reasons.append(f"{demand.agency_share:.0%} of postings via staffing agencies")

    if score >= 4:
        rating = "Hard to fill"
    elif score >= 2:
        rating = "Competitive"
    else:
        rating = "Favourable"
    return OutlookSignals(baseline_rating=rating, reasons=reasons, signals=signals)
