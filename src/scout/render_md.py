"""Render a MarketBrief as readable Markdown. Pure template: no LLM, so nothing can drift from the JSON."""
from __future__ import annotations

from scout.schemas import MarketBrief

BADGE = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "⚪ Low"}
OUTLOOK = {"Favourable": "🟢 Favourable", "Competitive": "🟠 Competitive", "Hard to fill": "🔴 Hard to fill"}


def _money(x: float | None, cur: str) -> str:
    return "n/a" if x is None else f"{cur} {x:,.0f}"


def _pct(x) -> str:
    return "n/a" if x is None else f"{float(x) * 100:.0f}%"


def render_markdown(b: MarketBrief) -> str:
    L: list[str] = []
    L.append(f"# Talent Market Brief: {b.role} · {b.location}")
    L.append(f"_Generated {b.generated_at:%Y-%m-%d %H:%M} UTC · status: **{b.status}**_\n")
    L.append("## Summary\n")
    L.append(b.summary + "\n")

    if b.hiring_outlook:
        o = b.hiring_outlook
        L.append("## Hiring outlook\n")
        L.append(f"**{OUTLOOK.get(o.rating, o.rating)}**: {o.reason}\n")
        if o.baseline_rating != o.rating:
            L.append(f"_Rule-based baseline said **{o.baseline_rating}**; the writer adjusted it using the signals below._\n")
        L.append("| Signal | Value |\n|---|---|")
        for k, v in o.signals.items():
            val = _pct(v) if isinstance(v, float) and 0 <= v <= 1 and ("share" in k or "pct" in k) else ("n/a" if v is None else f"{v:,}" if isinstance(v, (int, float)) else v)
            L.append(f"| {k.replace('_', ' ')} | {val} |")
        L.append("")

    k = b.key_numbers
    if b.status == "ok":
        cur = k.get("salary_currency") or ""
        L.append("## Key numbers\n")
        L.append("| Metric | Value |\n|---|---|")
        L.append(f"| Relevant postings analysed | {k.get('relevant_postings_analysed')} |")
        L.append(f"| Matching postings in market (jobs API total) | {k.get('total_matching_postings_in_market'):,} |")
        L.append(f"| Posted in the last 7 days | {_pct(k.get('share_posted_last_7_days'))} |")
        L.append(f"| Distinct employers | {k.get('distinct_employers')} |")
        thin = " (too few salaries to rely on)" if (k.get("salaries_used") or 0) < 5 else ""
        L.append(f"| Median salary (annual) | {_money(k.get('salary_median_annual'), cur)}{thin} |")
        L.append(f"| Middle 50% (P25–P75) | {_money(k.get('salary_p25_annual'), cur)} – {_money(k.get('salary_p75_annual'), cur)}{thin} |")
        L.append(f"| Postings disclosing pay | {_pct(k.get('pay_disclosure_share'))} ({k.get('salaries_used')} salaries used) |")
        L.append("")

    if b.insights:
        L.append("## Insights\n")
        L.append("| # | Finding | Confidence | Postings behind it |\n|---|---|---|---|")
        for i, ins in enumerate(b.insights, 1):
            L.append(f"| {i} | {ins.statement} | {BADGE[ins.confidence]} | {ins.evidence_count} |")
        L.append("\n_Confidence: High = 30+ consistent postings; Medium = 10–29 or mixed evidence; Low = under 10 (directional only)._\n")

    if b.recommendations:
        r = b.recommendations
        L.append("## Recommendations\n")
        L.append(f"- **Job title:** {r.job_title}")
        if r.salary_band:
            sb = r.salary_band
            L.append(f"- **Salary band:** {_money(sb.low, sb.currency)} – {_money(sb.high, sb.currency)} per year ({sb.basis})")
        else:
            L.append(f"- **Salary band:** not recommended. {r.salary_band_note or ''}")
        L.append(f"- **Lead the job description with:** {', '.join(r.lead_skills) or 'n/a'}\n")

    if b.top_skills:
        L.append("## Most-requested skills\n")
        if k.get("skill_basis") == "market":
            L.append(f"_Share of all {k.get('skill_base_postings')} postings with this title whose full description "
                     "mentions the skill (Adzuna full-text counts)._\n")
        else:
            L.append("_Mentions in the ~500-character description snippets of the analysed postings (undercounts)._\n")
        L.append("| Skill | Postings | Share |\n|---|---|---|")
        for s in b.top_skills[:12]:
            L.append(f"| {s.skill} | {s.count} | {_pct(s.share)} |")
        L.append("")
    if b.top_employers:
        L.append("## Top hiring employers\n")
        L.append("| Employer | Postings | Staffing agency? |\n|---|---|---|")
        for e in b.top_employers[:8]:
            L.append(f"| {e.name} | {e.count} | {'yes' if e.is_agency else ''} |")
        L.append("")

    n = b.run_notes
    L.append("## Run notes\n")
    if n.questions_and_answers:
        L.append("**Questions asked**\n")
        for qa in n.questions_and_answers:
            L.append(f"- Q: {qa.question}  \n  A: {qa.answer}")
        L.append("")
    else:
        L.append("- No clarifying questions were needed.")
    L.append(f"- Postings fetched: {n.postings_fetched} · after de-duplication: {n.postings_after_dedupe} · relevant & analysed: {n.postings_analysed}")
    L.append(f"- Search retries (broadening): {n.search_retries}")
    if n.queries_run:
        L.append(f"- Queries run: {len(n.queries_run)}")
        for q in n.queries_run[:12]:
            L.append(f"  - `{q}`")
    if n.assumptions:
        L.append("\n**Assumptions**\n")
        L += [f"- {a}" for a in n.assumptions]
    L.append("\n**Data caveats**\n")
    L += [f"- {c}" for c in n.data_caveats]
    if n.errors:
        L.append("\n**Errors handled**\n")
        L += [f"- {e}" for e in n.errors[:10]]
    if n.notes:
        L.append("\n<details><summary>Agent decision log</summary>\n")
        L += [f"- {x}" for x in n.notes]
        L.append("\n</details>")

    if b.evidence:
        L.append("\n## Evidence: sample postings\n")
        for e in b.evidence:
            L.append(f"- [{e['title']}]({e['url']}) · {e.get('company') or ''} · {e.get('location') or ''} · {e.get('created') or ''} · id `{e['id']}`")
    return "\n".join(L) + "\n"
