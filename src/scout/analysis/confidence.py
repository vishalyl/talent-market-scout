"""Confidence tags: set by code from the evidence behind an insight, never by the LLM.

Thresholds (n = postings behind the insight):
  High   n >= 30 and the evidence is consistent
  Medium 10 <= n < 30, or n >= 30 but mixed (wide pay spread, mostly converted pay, broadened search)
  Low    n < 10

Why: with fewer than 10 data points a single posting moves a share or median by 10%+.
At 30+ the sampling error on a share is about +/-9 percentage points or less (95% CI,
p=0.5: 1.96*sqrt(.25/30) = 0.18 wide), which is enough to share with a client.
"""
from __future__ import annotations

from scout import config
from scout.schemas import Confidence, MarketStats


def _base(n: int) -> Confidence:
    if n >= config.HIGH_MIN_EVIDENCE:
        return "High"
    if n >= config.MEDIUM_MIN_EVIDENCE:
        return "Medium"
    return "Low"


def _downgrade(c: Confidence) -> Confidence:
    return {"High": "Medium", "Medium": "Low", "Low": "Low"}[c]


def confidence_for(stat_ref: str, evidence_count: int, stats: MarketStats) -> tuple[Confidence, str]:
    """Return (tag, reason) for an insight resting on `stat_ref` with `evidence_count` postings."""
    tag = _base(evidence_count)
    reasons = [f"{evidence_count} postings"]
    if stat_ref.startswith("salary"):
        s = stats.salary
        if s.median and s.p25 is not None and s.p75 is not None and s.median > 0:
            spread = (s.p75 - s.p25) / s.median
            if spread > 0.6 and tag != "Low":
                tag = _downgrade(tag)
                reasons.append(f"wide pay spread (IQR/median={spread:.2f})")
        if s.n_disclosed and s.n_period_converted / s.n_disclosed > 0.5 and tag != "Low":
            tag = _downgrade(tag)
            reasons.append("most pay converted from hourly/monthly")
    elif stat_ref.startswith("skills:") or stat_ref.startswith("themes:"):
        # a skill seen in only a small share of postings is directional even when n is large
        name = stat_ref.split(":", 1)[1].lower()
        pool = stats.skills if stat_ref.startswith("skills:") else stats.themes
        share = next((x.share for x in pool if getattr(x, "skill", getattr(x, "label", "")).lower() == name),
                     evidence_count / max(stats.demand.n_analysed, 1))
        if share < 0.15 and tag == "High":
            tag = "Medium"
            reasons.append("appears in under 15% of postings")
    if stats.broadened and tag == "High":
        tag = "Medium"
        reasons.append("search had to be broadened")
    return tag, "; ".join(reasons)
