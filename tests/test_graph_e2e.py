"""End-to-end graph runs with a fake LLM and fake jobs API."""
import json
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from scout import llm
from scout.cli import run
from scout.context import ScoutContext
from scout.graph import build_graph, make_serde
from scout.tools import adzuna
from tests.fakes import FakeAdzuna, FakeBackend, FakeToolModel, make_raw_postings


def test_clear_request_goes_straight_through():
    state = run("Data Analyst, Bangalore", output_root="out")
    b = state["brief"]
    assert b.status == "ok"
    assert b.run_notes.questions_and_answers == []
    assert b.run_notes.postings_analysed >= 30
    assert b.insights and all(i.evidence_count > 0 for i in b.insights)
    # skills: Postgres/PostgreSQL merged into one canonical skill
    names = [s.skill for s in b.top_skills]
    assert "PostgreSQL" in names and "Postgres" not in names
    # invented posting ids from the extractor are dropped
    assert all(i != "invented-id" for s in b.top_skills for i in s.posting_ids)
    assert b.recommendations.salary_band is not None
    out = Path(state["output_dir"])
    assert (out / "brief.json").exists() and (out / "brief.md").exists() and (out / "postings.jsonl").exists()
    json.loads((out / "brief.json").read_text(encoding="utf-8"))


def test_ambiguous_request_pauses_and_resumes_on_same_thread():
    adzuna.set_client(FakeAdzuna(make_raw_postings(80, title="Software Engineer", city="Austin", state="Texas", country="US")))
    g = build_graph(checkpointer=InMemorySaver(serde=make_serde()))
    cfg = {"configurable": {"thread_id": "t1"}}
    ctx = ScoutContext(output_root="out")
    out = g.invoke({"raw_request": "Engineer, Texas"}, cfg, context=ctx)
    assert "__interrupt__" in out
    payload = out["__interrupt__"][0].value
    assert payload["type"] == "clarification"
    assert 1 <= len(payload["questions"]) <= 3
    assert g.get_state(cfg).next == ("ask_user",)
    answers = {q["question"]: ("Software" if "kind" in q["question"].lower() else "All of Texas") for q in payload["questions"]}
    out = g.invoke(Command(resume=answers), cfg, context=ctx)
    # may ask once more (LLM judge), answer generically
    rounds = 0
    while "__interrupt__" in out and rounds < 3:
        qs = out["__interrupt__"][0].value["questions"]
        out = g.invoke(Command(resume={q["question"]: "All of Texas" for q in qs}), cfg, context=ctx)
        rounds += 1
    b = out["brief"]
    assert b.status == "ok"
    assert b.role == "Software Engineer"
    assert len(b.run_notes.questions_and_answers) >= 1


def test_thin_market_broadens_twice_then_continues():
    adzuna.set_client(FakeAdzuna(make_raw_postings(6)))
    state = run("Data Analyst, Bangalore", output_root="out")
    b = state["brief"]
    assert b.run_notes.search_retries == 2
    assert b.status == "ok"
    assert all(i.confidence == "Low" for i in b.insights)
    assert any("broadened" in a.lower() for a in b.run_notes.assumptions)


def test_zero_results_gives_insufficient_data_brief():
    adzuna.set_client(FakeAdzuna([]))
    state = run("Data Analyst, Bangalore", output_root="out")
    assert state["brief"].status == "insufficient_data"
    assert state["brief"].run_notes.search_retries == 2


def test_rate_limit_errors_do_not_crash():
    adzuna.set_client(FakeAdzuna(make_raw_postings(120), fail_times=1))
    state = run("Data Analyst, Bangalore", output_root="out")
    b = state["brief"]
    assert b.status == "ok"
    assert any("429" in e for e in b.run_notes.errors)


def test_more_than_200_postings_are_batched():
    pool = make_raw_postings(450)
    adzuna.set_client(FakeAdzuna(pool, per_page=250))
    backend = FakeBackend()
    llm.set_backend(backend)
    state = run("Data Analyst, Bangalore", output_root="out")
    assert backend.calls.count("BatchExtraction") >= 6       # 250+ postings / 40 per batch
    assert state["brief"].run_notes.postings_analysed > 200


def test_unsupported_country():
    state = run("Nurse, Nairobi", output_root="out")
    assert state["brief"].status == "unsupported_market"


def test_brief_validation_retry_then_success():
    backend = FakeBackend(bad_brief_times=1)
    llm.set_backend(backend)
    state = run("Data Analyst, Bangalore", output_root="out")
    assert backend.calls.count("BriefDraft") == 2
    assert "98765" not in state["brief"].summary


def test_brief_writer_always_bad_falls_back_safely():
    llm.set_backend(FakeBackend(bad_brief_times=5))
    state = run("Data Analyst, Bangalore", output_root="out")
    b = state["brief"]
    assert "98765" not in b.summary            # unverified numbers never reach the brief
    assert b.insights == []
    assert any("Dropped" in n for n in b.run_notes.notes)


def test_llm_outage_uses_fallbacks():
    llm.set_backend(FakeBackend(tool_model=FakeToolModel(fail=True),
                                fail_schemas={"HiringRequest", "ClarityAssessment", "SearchPlan", "TitleVerdicts", "BriefDraft"}))
    state = run("Data Analyst, Bangalore", output_root="out")
    b = state["brief"]
    assert b.status == "ok"
    assert b.run_notes.postings_analysed > 0


def test_vague_answers_stop_after_two_rounds():
    adzuna.set_client(FakeAdzuna(make_raw_postings(80, title="Engineer", city="Austin", state="Texas", country="US")))
    state = run("Engineer, Texas", answers=["idk", "whatever", "idk", "no idea", "?", "?"], output_root="out")
    b = state["brief"]
    assert len(b.run_notes.questions_and_answers) <= 6
    assert b.run_notes.assumptions


def test_plan_review_edit():
    g = build_graph()
    cfg = {"configurable": {"thread_id": "p1"}}
    ctx = ScoutContext(auto_approve_plan=False, output_root="out")
    out = g.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg, context=ctx)
    assert out["__interrupt__"][0].value["type"] == "plan_review"
    out = g.invoke(Command(resume={"action": "edit", "plan": {"title_variants": ["BI Analyst"]}}), cfg, context=ctx)
    assert out["plan"].title_variants == ["BI Analyst"]
    assert out["brief"].status == "ok"


def test_currency_preference_remembered_across_runs():
    g = build_graph()
    ctx = ScoutContext(output_root="out")
    g.invoke({"raw_request": "Data Analyst, Bangalore in INR", "user_id": "u1"}, {"configurable": {"thread_id": "a"}}, context=ctx)
    out = g.invoke({"raw_request": "Data Analyst, Bangalore", "user_id": "u1"}, {"configurable": {"thread_id": "b"}}, context=ctx)
    assert out["used_preferences"].get("currency") == "INR"
