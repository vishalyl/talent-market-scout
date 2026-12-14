"""Streamlit UI for the Talent Market Scout LangGraph agent."""
from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)  # relative paths (.cache, runs) resolve against the project

import pandas as pd
import streamlit as st
from langgraph.types import Command

# On Streamlit Community Cloud, keys live in st.secrets, not .env. Copy them into the environment
# BEFORE importing scout.config, which reads os.environ at import time.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float, bool)) and _k not in os.environ:
            os.environ[_k] = str(_v)
except Exception:  # no secrets.toml locally: .env is used instead
    pass

from scout import config
from scout.cli import STEP_LABELS
from scout.context import ScoutContext
from scout.graph import build_persistent_graph
from scout.render_md import render_markdown
from scout.schemas import MarketBrief

st.set_page_config(page_title="Talent Market Scout", page_icon="🧭", layout="wide")

OTHER = "Other (type below)"
OUTLOOK_COLORS = {"Favourable": "#16a34a", "Competitive": "#ea580c", "Hard to fill": "#dc2626"}


@st.cache_resource
def get_graph():
    return build_persistent_graph()


# ------------------------------------------------------------------ helpers
def ss_default(key, value):
    if key not in st.session_state:
        st.session_state[key] = value


def make_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 80}


def money(v, cur="") -> str:
    return "n/a" if v is None else f"{cur} {v:,.0f}".strip()


SYMBOLS = {"USD": "$", "GBP": "£", "EUR": "€", "INR": "₹", "AUD": "A$", "CAD": "C$", "SGD": "S$", "NZD": "NZ$"}


def compact(v, cur="") -> str:
    """Short money for metric tiles: ₹14.5L, $142k, £1.2M."""
    if v is None:
        return "n/a"
    sym = SYMBOLS.get(cur, f"{cur} " if cur else "")
    if cur == "INR":
        return f"{sym}{v / 1e5:.1f}L"
    if v >= 1e6:
        return f"{sym}{v / 1e6:.2f}M"
    return f"{sym}{v / 1e3:.0f}k"


def pct(v) -> str:
    return "n/a" if v is None else f"{float(v) * 100:.0f}%"


def to_brief(obj):
    if obj is None:
        return None
    try:
        return obj if isinstance(obj, MarketBrief) else MarketBrief.model_validate(obj)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not read the brief: {e}")
        return None


def pending_interrupt(graph, cfg):
    """Return (state, interrupt payload or None) for a thread."""
    state = graph.get_state(cfg)
    if state.next:
        for t in state.tasks:
            if getattr(t, "interrupts", None):
                return state, t.interrupts[0].value
    return state, None


def describe_update(chunk: dict) -> list[str]:
    lines = []
    for node, delta in chunk.items():
        if node.startswith("__"):
            continue
        extra = ""
        if isinstance(delta, dict):
            notes = delta.get("run_notes") or []
            if notes:
                extra = f": {notes[-1]}"
            if node == "fetch_agent":
                msgs = delta.get("messages") or []
                calls = getattr(msgs[-1], "tool_calls", []) if msgs else []
                if calls:
                    extra = ": " + "; ".join(
                        f"search_jobs({c['args'].get('what')!r}, {c['args'].get('where')!r})" for c in calls)
        lines.append(f"- **{STEP_LABELS.get(node, node)}**{extra}")
    return lines


def run_graph(inp) -> None:
    """Stream the graph inside st.status. Stores any interrupt payload and reruns."""
    graph = get_graph()
    cfg = make_config(st.session_state.thread_id)
    ctx = ScoutContext(auto_approve_plan=not st.session_state.review_plan)
    interrupted = None
    try:
        with st.status("Working on it...", expanded=True) as status:
            for chunk in graph.stream(inp, cfg, context=ctx, stream_mode="updates"):
                if "__interrupt__" in chunk:
                    interrupted = chunk["__interrupt__"][0].value
                    break
                for line in describe_update(chunk):
                    st.markdown(line)
            status.update(label="Needs your input" if interrupted else "Done",
                          state="complete", expanded=False)
    except Exception as e:  # noqa: BLE001
        st.error(f"The run failed: {type(e).__name__}: {e}")
        return
    st.session_state.pending = interrupted
    st.rerun()


# ------------------------------------------------------------------ forms
def clarification_form(payload: dict) -> None:
    box = st.empty()   # cleared on submit so the form doesn't linger above the progress log
    with box.container():
        submitted, answers = _clarification_fields(payload)
    if submitted:
        box.empty()
        st.session_state.pending = None
        st.success("Answers: " + " · ".join(f"{v}" for v in answers.values() if v))
        run_graph(Command(resume=answers))


def _clarification_fields(payload: dict):
    st.subheader("A few quick questions")
    st.caption(f"Round {payload.get('round', 1)}: answers help the agent search the right market.")
    with st.form("clarify"):
        answers = {}
        for i, q in enumerate(payload["questions"]):
            st.markdown(f"**{q['question']}**")
            opts = q.get("options") or []
            choice = None
            if opts:
                choice = st.radio("Options", opts + [OTHER], key=f"radio_{i}", label_visibility="collapsed")
            typed = st.text_input("Your answer" if not opts else "Other answer", key=f"txt_{i}",
                                  label_visibility="visible" if not opts else "collapsed",
                                  placeholder="Type here" if not opts else "Used only if you chose Other")
            answers[q["question"]] = typed.strip() if (not opts or choice == OTHER) else choice
        submitted = st.form_submit_button("Submit answers", type="primary")
    return submitted, answers


def plan_form(payload: dict) -> None:
    plan = payload["plan"]
    box = st.empty()
    with box.container():
        st.subheader("Review the search plan")
        if plan.get("rationale"):
            st.caption(plan["rationale"])
        with st.form("plan"):
            titles = st.text_input("Title variants (comma-separated)", ", ".join(plan.get("title_variants", [])))
            where = st.text_input("Where", plan.get("where", ""))
            days = st.number_input("Max days old", 1, 365, int(plan.get("max_days_old", 30)))
            areas = st.text_input("Area keywords (comma-separated)", ", ".join(plan.get("area_keywords", [])))
            remote = st.checkbox("Include remote postings", bool(plan.get("include_remote", False)))
            c1, c2 = st.columns(2)
            approve = c1.form_submit_button("Approve", type="primary")
            edit = c2.form_submit_button("Approve with edits")
    if approve or edit:
        box.empty()
        st.success("Plan approved" + (" with your edits" if edit else ""))
    if approve:
        st.session_state.pending = None
        run_graph(Command(resume={"action": "approve"}))
    elif edit:
        split = lambda s: [x.strip() for x in s.split(",") if x.strip()]  # noqa: E731
        new_plan = {"title_variants": split(titles), "where": where.strip(), "max_days_old": int(days),
                    "area_keywords": split(areas), "include_remote": remote}
        st.session_state.pending = None
        run_graph(Command(resume={"action": "edit", "plan": new_plan}))


# ------------------------------------------------------------------ result
def postings_table(values: dict) -> pd.DataFrame | None:
    """The relevant postings the agent found, newest first, as a table with links."""
    by_id = {}
    for p in values.get("postings") or []:
        p = p if isinstance(p, dict) else p.model_dump()
        by_id[p["id"]] = p
    rows = []
    for i in values.get("relevant_ids") or []:
        p = by_id.get(i)
        if not p:
            continue
        lo, hi = p.get("salary_min"), p.get("salary_max")
        pay = ""
        if lo and not p.get("salary_is_predicted"):
            pay = f"{lo:,.0f}" + (f" – {hi:,.0f}" if hi and hi != lo else "")
        created = p.get("created")
        rows.append({"Job title": p.get("title"), "Company": p.get("company") or "", "Location": p.get("location"),
                     "Stated pay": pay, "Posted": str(created)[:10] if created else "", "Link": p.get("url") or None})
    if not rows:
        return None
    return pd.DataFrame(rows).sort_values("Posted", ascending=False)


def show_brief(brief: MarketBrief, values: dict | None = None) -> None:
    heading = " — ".join(x for x in (brief.role, brief.location) if x) or "No brief produced"
    st.header(heading)
    if brief.status != "ok":
        st.warning(brief.summary)
        notes = brief.run_notes
        with st.expander("Run notes", expanded=True):
            for n in dict.fromkeys(notes.notes + notes.data_caveats + notes.errors + notes.assumptions):
                st.markdown(f"- {n}")
        download_buttons(brief)
        return

    st.write(brief.summary)
    o = brief.hiring_outlook
    if o:
        color = OUTLOOK_COLORS.get(o.rating, "#6b7280")
        st.markdown(
            f"<span style='background:{color};color:white;padding:4px 14px;border-radius:14px;"
            f"font-weight:600'>{o.rating}</span> &nbsp; {o.reason}", unsafe_allow_html=True)
        st.write("")

    k = brief.key_numbers
    cur = k.get("salary_currency") or ""
    n_sal = int(k.get("salaries_used") or 0)
    enough_pay = n_sal >= config.MIN_SALARIES_FOR_BAND
    cols = st.columns(5)
    cols[0].metric("Postings analysed", k.get("relevant_postings_analysed", "n/a"),
                   help=f"Relevant postings read in detail, out of {k.get('total_matching_postings_in_market', 'n/a')} matching in the market.")
    cols[1].metric("Median pay (annual)", compact(k.get("salary_median_annual"), cur) if enough_pay else "n/a",
                   help=f"Employer-stated salaries only ({n_sal} found). Shown when there are at least {config.MIN_SALARIES_FOR_BAND}.")
    cols[2].metric("P25 – P75", f"{compact(k.get('salary_p25_annual'), cur)} – {compact(k.get('salary_p75_annual'), cur)}"
                   if enough_pay else "n/a", help="Middle 50% of employer-stated annual pay.")
    cols[3].metric("Pay disclosed", pct(k.get("pay_disclosure_share")), help=f"{n_sal} postings state pay.")
    cols[4].metric("Distinct employers", k.get("distinct_employers", "n/a"))

    if brief.insights:
        st.subheader("Insights")
        st.dataframe(pd.DataFrame([{"Finding": i.statement, "Confidence": i.confidence,
                                    "Postings behind it": i.evidence_count} for i in brief.insights]),
                     hide_index=True, width='stretch')

    r = brief.recommendations
    if r:
        st.subheader("Recommendations")
        st.markdown(f"- **Job title:** {r.job_title}")
        if r.salary_band:
            b = r.salary_band
            st.markdown(f"- **Salary band:** {money(b.low, b.currency)} - {money(b.high, b.currency)} per year ({b.basis})")
        elif r.salary_band_note:
            st.markdown(f"- **Salary band:** {r.salary_band_note}")
        st.markdown(f"- **Lead with skills:** {', '.join(r.lead_skills)}")

    left, right = st.columns(2)
    with left:
        if brief.top_skills:
            st.subheader("Top skills")
            base = k.get("skill_base_postings")
            if k.get("skill_basis") == "market":
                st.caption(f"Share of all {base} postings with this title whose full description mentions the skill "
                           "(Adzuna full-text count).")
            else:
                st.caption(f"Mentions in the short snippets of {base} analysed postings (undercounts).")
            st.dataframe(pd.DataFrame([{"Skill": s.skill, "Share": s.share * 100, "Postings": s.count}
                                       for s in brief.top_skills[:15]]),
                         column_config={"Share": st.column_config.ProgressColumn("Share", format="%.0f%%",
                                                                                min_value=0, max_value=100)},
                         hide_index=True, width='stretch')
    with right:
        if brief.top_employers:
            st.subheader("Top employers")
            st.dataframe(pd.DataFrame([{"Employer": e.name, "Postings": e.count,
                                        "Agency": "yes" if e.is_agency else ""} for e in brief.top_employers]),
                         hide_index=True, width='stretch')

    n = brief.run_notes
    with st.expander("Run notes"):
        for qa in n.questions_and_answers:
            st.markdown(f"- Q: {qa.question} -> **{qa.answer}**")
        if n.queries_run:
            st.markdown("**Queries run**")
            for q in n.queries_run:
                st.markdown(f"- {q}")
        st.markdown(f"Fetched {n.postings_fetched}, after de-dupe {n.postings_after_dedupe}, "
                    f"relevant {n.postings_relevant}, analysed {n.postings_analysed}.")
        for label, items in (("Assumptions", n.assumptions), ("Data caveats", n.data_caveats),
                             ("Errors", n.errors), ("Notes", n.notes)):
            if items:
                st.markdown(f"**{label}**")
                for it in dict.fromkeys(items):
                    st.markdown(f"- {it}")

    jobs = postings_table(values or {})
    if jobs is not None:
        st.subheader(f"Job postings found ({len(jobs)})")
        st.caption("Live postings from the Adzuna jobs API that matched the role and location. "
                   "Pay is shown only when the employer stated it. Click a link to open the posting.")
        st.dataframe(jobs, hide_index=True, width='stretch', height=380,
                     column_config={"Link": st.column_config.LinkColumn("Link", display_text="Open")})
    elif brief.evidence:
        with st.expander("Evidence (sample postings)", expanded=True):
            for e in brief.evidence:
                title = f"{e.get('title')} - {e.get('company') or 'n/a'} ({e.get('location') or ''})"
                st.markdown(f"- [{title}]({e['url']})" if e.get("url") else f"- {title}")

    download_buttons(brief)


def download_buttons(brief: MarketBrief) -> None:
    c1, c2, _ = st.columns([1, 1, 4])
    c1.download_button("Download brief.json", brief.model_dump_json(indent=2), "brief.json", "application/json")
    c2.download_button("Download brief.md", render_markdown(brief), "brief.md", "text/markdown")


# ------------------------------------------------------------------ app
def new_run() -> None:
    st.session_state.thread_id = None
    st.session_state.pending = None
    st.session_state.request_text = ""
    st.query_params.clear()


ss_default("thread_id", None)
ss_default("pending", None)
ss_default("review_plan", False)
ss_default("request_text", "")

# Restore the thread from the URL after a reload / app restart.
if st.session_state.thread_id is None and st.query_params.get("thread"):
    st.session_state.thread_id = st.query_params["thread"]

with st.sidebar:
    st.header("Settings")
    st.session_state.user_id = st.text_input("User id (saved preferences)", value="default")
    st.checkbox("Review the search plan before searching", key="review_plan")
    st.button("New run", on_click=new_run, width='stretch')
    if not config.ADZUNA_APP_ID or not config.LLM_KEY_SET:
        missing = [n for n, ok in (("ADZUNA_APP_ID", bool(config.ADZUNA_APP_ID)),
                                   ("an LLM key (OPENAI_API_KEY or GOOGLE_API_KEY)", config.LLM_KEY_SET)) if not ok]
        st.warning("Missing API keys: " + ", ".join(missing) + ". Set them in .env.")
    else:
        st.success(f"API keys configured · LLM: {config.LLM_PROVIDER} ({config.PRIMARY_MODEL})")
    with st.expander("How it works"):
        st.markdown(
            "1. **Intake**: parse the request and apply saved preferences\n"
            "2. **Clarity check**: ask up to 3 questions if the request is ambiguous (pause)\n"
            "3. **Plan search**: titles, location, recency (optional review pause)\n"
            "4. **Fetch agent + tools**: LLM calls the job search API, loops until done\n"
            "5. **Collect**: dedupe and filter by location; broaden the search if too few\n"
            "6. **Analyse batches** in parallel: relevance, skills, themes\n"
            "7. **Aggregate**: salary, demand and outlook computed in code\n"
            "8. **Write and validate brief**, then render brief.md / brief.json")

st.title("Talent Market Scout")
st.caption("Evidence-backed hiring market briefs for a role and location.")

EXAMPLES = ["Software Engineer, Bangalore", "Engineer, Hyderabad", "Sales Executive, Mumbai",
            "Engineer, Texas", "Registered Nurse, London"]


def use_example(text: str) -> None:
    st.session_state.request_text = text


st.caption("Try an example (India and abroad; Hyderabad and Texas show the clarifying questions):")
ex_cols = st.columns(len(EXAMPLES))
for col, ex in zip(ex_cols, EXAMPLES):
    col.button(ex, on_click=use_example, args=(ex,), width='stretch')

with st.form("request_form"):
    req_text = st.text_input("Hiring request", key="request_text",
                             placeholder='e.g. "Data Analyst, Bangalore" or "Engineer, Texas"')
    run_clicked = st.form_submit_button("Run", type="primary")

if run_clicked:
    if not req_text.strip():
        st.warning("Enter a hiring request first.")
    else:
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.pending = None
        st.query_params["thread"] = st.session_state.thread_id
        run_graph({"raw_request": req_text.strip(), "user_id": st.session_state.get("user_id", "default")})

# Show the current state of the thread (resumed from URL or in-session).
if st.session_state.thread_id:
    try:
        graph = get_graph()
        cfg = make_config(st.session_state.thread_id)
        state, payload = pending_interrupt(graph, cfg)
        if payload is None and st.session_state.pending:
            payload = st.session_state.pending
        if payload:
            if payload.get("type") == "plan_review":
                plan_form(payload)
            else:
                clarification_form(payload)
        else:
            brief = to_brief((state.values or {}).get("brief"))
            if brief:
                show_brief(brief, state.values or {})
            elif state.values:
                st.info("This run has no brief yet.")
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not load the run: {type(e).__name__}: {e}")
