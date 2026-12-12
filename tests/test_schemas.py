"""LLM output is messy: lenient schemas must coerce instead of failing whole batches."""
from scout.schemas import BatchExtraction, BriefDraft, ClarityAssessment, HiringRequest, PostingExtraction


def test_null_lists_become_empty():
    b = BatchExtraction.model_validate({"items": [{"posting_id": "1", "is_relevant": True, "skills": None}], "themes": None})
    assert b.items[0].skills == [] and b.themes == []


def test_off_list_enums_fall_back():
    p = PostingExtraction.model_validate({"posting_id": "1", "is_relevant": False, "work_mode": "day shift",
                                          "seniority": "Senior", "salary_period_hint": "annual"})
    assert p.work_mode is None and p.seniority == "senior" and p.salary_period_hint == "unknown"
    r = HiringRequest.model_validate({"role": "x", "seniority": "mid-senior", "work_mode": "Remote"})
    assert r.seniority == "any" and r.work_mode == "remote"


def test_required_enum_gets_a_valid_value():
    d = BriefDraft.model_validate({"summary": "s", "insights": None, "recommended_job_title": "t", "lead_skills": None,
                                   "outlook_rating": "Very hard", "outlook_reason": "r"})
    assert d.insights == [] and d.outlook_rating in {"Favourable", "Competitive", "Hard to fill"}


def test_clarity_null_questions():
    c = ClarityAssessment.model_validate({"is_clear": True, "questions": None, "ambiguities": None})
    assert c.questions == [] and c.ambiguities == []
