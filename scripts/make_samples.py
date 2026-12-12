"""Generate the two required sample runs into samples/ using the REAL Adzuna API and your configured LLM.

    python scripts/make_samples.py

Requires an LLM key (OPENAI_API_KEY, ANTHROPIC_API_KEY or GOOGLE_API_KEY), ADZUNA_APP_ID and ADZUNA_APP_KEY in .env. The ambiguous run answers the
clarifying questions with the scripted answers below (they are recorded in transcript.md).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scout import config  # noqa: E402
from scout.cli import run  # noqa: E402

SAMPLES = [
    ("01_data_analyst_bangalore", "Data Analyst, Bangalore", []),
    ("02_engineer_texas", "Engineer, Texas", ["Software", "All of Texas", "All of Texas", "All of Texas"]),
]


def main() -> int:
    missing = [k for k, v in {"an LLM API key": config.LLM_KEY_SET,
                              "ADZUNA_APP_ID": config.ADZUNA_APP_ID, "ADZUNA_APP_KEY": config.ADZUNA_APP_KEY}.items() if not v]
    if missing:
        print(f"Missing in .env: {', '.join(missing)}")
        return 1
    only = set(sys.argv[1:])
    for folder, request, answers in SAMPLES:
        if only and folder not in only:
            continue
        print(f"\n=== {request} ===")
        state = run(request, answers=answers, output_root=str(ROOT / "runs"))
        src = Path(state["output_dir"])
        dst = ROOT / "samples" / folder
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        for name in ("brief.json", "brief.md", "transcript.md"):
            shutil.copy(src / name, dst / name)
        print(f"-> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
