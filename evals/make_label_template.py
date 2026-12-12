"""Create a labelling template from a real run: samples N postings from runs/<run>/postings.jsonl.

    python evals/make_label_template.py runs/<run_dir> --n 40 --role "Data Analyst" --location Bangalore

Then open evals/labels.jsonl and fill each "gold" block by hand (skills explicitly in the text,
is_relevant, salary_period). Run evals/run_eval.py afterwards.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--role", required=True)
    ap.add_argument("--location", default="")
    ap.add_argument("--seniority", default="any")
    ap.add_argument("--out", default="evals/labels.jsonl")
    a = ap.parse_args()
    rows = [json.loads(l) for l in Path(a.run_dir, "postings.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    random.Random(7).shuffle(rows)
    with open(a.out, "a", encoding="utf-8") as f:
        for p in rows[: a.n]:
            f.write(json.dumps({"role": a.role, "location": a.location, "seniority": a.seniority, "posting": p,
                                "gold": {"is_relevant": None, "skills": [], "salary_period": "unknown"}}, ensure_ascii=False) + "\n")
    print(f"Appended {min(a.n, len(rows))} postings to {a.out}. Fill the 'gold' fields by hand.")


if __name__ == "__main__":
    main()
