"""Measure the LLM steps against hand labels (uses the real model; costs a few cents).

    python evals/run_eval.py clarity              # clarity judge accuracy on evals/clarity_cases.jsonl
    python evals/run_eval.py extraction           # per-posting extraction vs evals/labels.jsonl
    python evals/run_eval.py extraction --model claude-sonnet-5-5   # compare models

Extraction metrics: skill precision / recall / F1 (after canonicalisation, micro-averaged),
relevance accuracy, salary-period accuracy (on postings whose gold period is known).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scout import config  # noqa: E402
from scout.analysis.skills import canonicalize  # noqa: E402


def eval_clarity(path: Path) -> dict:
    from scout.nodes.intake import assess_clarity, intake

    class _RT:  # minimal runtime stand-in: no store
        store = None
        context = None

    cases = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    correct, rows = 0, []
    for c in cases:
        st = {"raw_request": c["request"], "user_id": "eval"}
        st.update(intake(st, _RT()))
        st.update(assess_clarity(st))
        got = st["clarity"].is_clear
        correct += got == c["expected_clear"]
        rows.append((c["request"], c["expected_clear"], got, [q.question for q in st["clarity"].questions]))
    for r in rows:
        print(("OK  " if r[1] == r[2] else "MISS"), r[0], "| expected clear" if r[1] else "| expected ask", "| asked:", r[3])
    return {"clarity_accuracy": round(correct / len(cases), 3), "n": len(cases)}


def eval_extraction(path: Path) -> dict:
    from scout.nodes.analyze import analyze_batch
    from scout.schemas import HiringRequest, Posting

    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r["gold"].get("is_relevant") is not None]
    if not rows:
        return {"error": f"no labelled rows in {path}"}
    tp = fp = fn = 0
    rel_ok = per_ok = per_n = 0
    t0 = time.time()
    for i in range(0, len(rows), config.BATCH_SIZE):
        chunk = rows[i : i + config.BATCH_SIZE]
        req = HiringRequest(role=chunk[0]["role"], location=chunk[0]["location"], seniority=chunk[0].get("seniority", "any"))
        res = analyze_batch({"batch_id": i, "postings": [Posting.model_validate(r["posting"]) for r in chunk], "request": req})
        items = {it.posting_id: it for it in res["batch_results"][0].items}
        for r in chunk:
            gold = r["gold"]
            it = items.get(r["posting"]["id"])
            pred_sk = {canonicalize(s) for s in (it.skills if it else [])} - {None}
            gold_sk = {canonicalize(s) for s in gold.get("skills", [])} - {None}
            tp += len(pred_sk & gold_sk); fp += len(pred_sk - gold_sk); fn += len(gold_sk - pred_sk)
            rel_ok += bool(it) and it.is_relevant == gold["is_relevant"]
            if gold.get("salary_period", "unknown") != "unknown":
                per_n += 1
                per_ok += bool(it) and it.salary_period_hint == gold["salary_period"]
    p = tp / (tp + fp) if tp + fp else 0.0
    rcl = tp / (tp + fn) if tp + fn else 0.0
    return {
        "model": config.EXTRACTION_MODEL, "n_postings": len(rows),
        "skill_precision": round(p, 3), "skill_recall": round(rcl, 3),
        "skill_f1": round(2 * p * rcl / (p + rcl), 3) if p + rcl else 0.0,
        "relevance_accuracy": round(rel_ok / len(rows), 3),
        "salary_period_accuracy": round(per_ok / per_n, 3) if per_n else None,
        "seconds": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["clarity", "extraction"])
    ap.add_argument("--model", help="override EXTRACTION_MODEL (extraction) or PRIMARY_MODEL (clarity)")
    a = ap.parse_args()
    if a.model:
        if a.which == "extraction":
            config.EXTRACTION_MODEL = a.model
        else:
            config.PRIMARY_MODEL = a.model
    result = eval_clarity(ROOT / "evals/clarity_cases.jsonl") if a.which == "clarity" else eval_extraction(ROOT / "evals/labels.jsonl")
    print(json.dumps(result, indent=2))
    out = ROOT / "evals" / "results.jsonl"
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"which": a.which, **result}) + "\n")


if __name__ == "__main__":
    main()
