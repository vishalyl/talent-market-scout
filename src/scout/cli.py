"""Command-line driver: runs the graph and handles the pauses in the terminal.

    scout "Data Analyst, Bangalore"
    scout "Engineer, Texas" --review-plan
    scout "Engineer, Texas" --answers "Software" "All of Texas"   # non-interactive (scripts, samples)
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid

from langgraph.types import Command

from scout.context import ScoutContext
from scout.graph import build_graph, build_persistent_graph

STEP_LABELS = {
    "intake": "Parsed the request",
    "assess_clarity": "Checked if the request is clear",
    "ask_user": "Recorded your answers",
    "proceed_with_assumptions": "Proceeding on stated assumptions",
    "plan_search": "Drafted the search plan",
    "review_plan": "Plan reviewed",
    "fetch_agent": "Agent decided next searches",
    "tools": "Ran job searches",
    "collect": "Collected and filtered postings",
    "broaden": "Broadened the search",
    "analyze_batch": "Analysed a batch of postings",
    "aggregate": "Computed market statistics",
    "write_brief": "Drafted the brief",
    "validate_brief": "Validated the brief",
    "render": "Wrote the brief",
    "cannot_search": "Could not search",
}


def _print_progress(update: dict) -> None:
    for node, delta in update.items():
        if node.startswith("__"):
            continue
        label = STEP_LABELS.get(node, node)
        extra = ""
        if isinstance(delta, dict):
            notes = delta.get("run_notes") or []
            if notes:
                extra = f": {notes[-1]}"
            if node == "fetch_agent":
                msgs = delta.get("messages") or []
                calls = getattr(msgs[-1], "tool_calls", []) if msgs else []
                if calls:
                    extra = ": " + "; ".join(f"search_jobs({c['args'].get('what')!r}, {c['args'].get('where')!r})" for c in calls)
        print(f"  • {label}{extra}", file=sys.stderr)


def _ask_terminal(payload: dict, scripted: list[str]) -> object:
    if payload.get("type") == "plan_review":
        print("\nProposed search plan:\n" + json.dumps(payload["plan"], indent=2), file=sys.stderr)
        if scripted:
            return {"action": "approve"}
        ans = input("Approve this plan? [Y/n] (or type new comma-separated titles): ").strip()
        if not ans or ans.lower() in {"y", "yes"}:
            return {"action": "approve"}
        return {"action": "edit", "plan": {"title_variants": [t.strip() for t in ans.split(",") if t.strip()]}}
    answers = {}
    print(f"\nThe agent needs a little more detail (round {payload.get('round', 1)}):", file=sys.stderr)
    for q in payload["questions"]:
        opts = f"  options: {', '.join(q['options'])}" if q.get("options") else ""
        print(f"  ? {q['question']}{opts}", file=sys.stderr)
        if scripted:
            a = scripted.pop(0)
            print(f"    > {a}", file=sys.stderr)
        else:
            a = input("    > ")
        answers[q["question"]] = a
    return answers


def run(request: str, answers: list[str] | None = None, review_plan: bool = False, thread_id: str | None = None,
        user_id: str = "default", output_root: str = "runs", persistent: bool = False, graph=None) -> dict:
    graph = graph or (build_persistent_graph() if persistent else build_graph())
    config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}, "recursion_limit": 80}
    ctx = ScoutContext(auto_approve_plan=not review_plan, output_root=output_root)
    scripted = list(answers or [])
    inp: object = {"raw_request": request, "user_id": user_id}
    while True:
        interrupted = None
        for chunk in graph.stream(inp, config, context=ctx, stream_mode="updates"):
            if "__interrupt__" in chunk:
                interrupted = chunk["__interrupt__"][0].value
            else:
                _print_progress(chunk)
        if interrupted is None:
            break
        inp = Command(resume=_ask_terminal(interrupted, scripted))   # same thread_id -> resumes the paused node
    return graph.get_state(config).values


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Talent Market Scout: evidence-backed hiring market briefs.")
    ap.add_argument("request", help='e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--answers", nargs="*", help="pre-supplied answers to clarifying questions (non-interactive)")
    ap.add_argument("--review-plan", action="store_true", help="pause to approve/edit the search plan")
    ap.add_argument("--user", default="default", help="user id for saved preferences")
    ap.add_argument("--out", default="runs", help="output folder")
    ap.add_argument("--persistent", action="store_true", help="use SQLite checkpointer/store (survives restarts)")
    ap.add_argument("--thread", default=None, help="thread id (resume a paused run with --persistent)")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass
    state = run(args.request, args.answers, args.review_plan, args.thread, args.user, args.out, args.persistent)
    brief = state.get("brief")
    if brief is None:
        print("No brief produced.", file=sys.stderr)
        return 1
    print(f"\nBrief written to {state.get('output_dir')}/ (brief.md, brief.json)\n", file=sys.stderr)
    from scout.render_md import render_markdown
    print(render_markdown(brief))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
