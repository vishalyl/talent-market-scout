"""Test doubles: a scripted LLM backend and an in-memory Adzuna client. No network, no keys."""
from __future__ import annotations

import itertools
import random
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from scout.schemas import (
    BatchExtraction,
    BriefDraft,
    ClarifyingQuestion,
    ClarityAssessment,
    HiringRequest,
    InsightDraft,
    PostingExtraction,
    SearchPlan,
    Theme,
)

SKILL_POOL = ["SQL", "Python", "Excel", "Power BI", "Tableau", "Postgres", "PostgreSQL", "Statistics", "AWS", "Spark"]


def make_raw_postings(n: int, title: str = "Data Analyst", city: str = "Bangalore", state: str = "Karnataka",
                      country: str = "IN", seed: int = 0, salary: bool = True, start_id: int = 0) -> list[dict]:
    rnd = random.Random(seed)
    now = datetime.now(timezone.utc)
    out = []
    for i in range(n):
        k = start_id + i
        skills = rnd.sample(SKILL_POOL, 3)
        has_pay = salary and rnd.random() < 0.6
        lo = rnd.randint(5, 9) * 100_000
        out.append({
            "id": f"job{k}",
            "title": (f"{title} - Unit {k}" if i % 5 else f"Senior {title} - Unit {k}"),
            "company": {"display_name": f"Company {k % 17}"},
            "location": {"display_name": f"{city}, {state}", "area": [country, state, city]},
            "created": (now - timedelta(days=rnd.randint(0, 40))).isoformat(),
            "description": f"We need a {title} with {', '.join(skills)}. Rotational shifts. Unique {k}.",
            "redirect_url": f"https://example.com/job{k}",
            "salary_min": lo if has_pay else None,
            "salary_max": lo + 200_000 if has_pay else None,
            "salary_is_predicted": "0" if has_pay else "1",
            "category": {"label": "IT Jobs"},
        })
    return out


class FakeAdzuna:
    """Returns pages from a fixed pool; can simulate errors and thin markets."""

    def __init__(self, pool: list[dict] | None = None, fail_times: int = 0, per_page: int = 50):
        self.pool = pool if pool is not None else make_raw_postings(120)
        self.fail_times = fail_times
        self.per_page = per_page
        self.calls: list[dict] = []

    def search(self, what, where, country, page=1, max_days_old=30, title_only=False, exclude=None):
        from scout.tools.adzuna import AdzunaError
        self.calls.append(dict(what=what, where=where, country=country, page=page, max_days_old=max_days_old))
        if self.fail_times > 0:
            self.fail_times -= 1
            raise AdzunaError("Adzuna HTTP 429 rate limited")
        start = (page - 1) * self.per_page
        return {"count": len(self.pool), "results": self.pool[start : start + self.per_page]}


class FakeToolModel:
    """Acts like a tool-calling chat model: first turn searches each title variant, then stops."""

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.counter = itertools.count()

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        if self.fail:
            raise RuntimeError("LLM down")
        # Find the latest kickoff ("Fetch round N...") and whether we've already searched since it.
        last_kick = max(i for i, m in enumerate(messages) if m.type == "human")
        after = messages[last_kick + 1 :]
        if any(isinstance(m, ToolMessage) for m in after):
            return AIMessage(content="Done fetching.")
        plan_json = re.search(r"(\{.*\})", messages[last_kick].content, re.S)
        plan = SearchPlan.model_validate_json(plan_json.group(1)) if plan_json else None
        titles = plan.title_variants if plan else ["data analyst"]
        calls = [{"name": "search_jobs", "id": f"call{next(self.counter)}", "type": "tool_call",
                  "args": {"what": t, "where": plan.where if plan else "", "country": plan.country_code if plan else "in",
                           "max_days_old": plan.max_days_old if plan else 30}} for t in titles[:2]]
        return AIMessage(content="", tool_calls=calls)


class FakeBackend:
    """Scripted structured outputs keyed by schema. Override any handler per test."""

    def __init__(self, ambiguous_first: bool = False, tool_model: FakeToolModel | None = None, bad_brief_times: int = 0,
                 fail_schemas: set[str] | None = None):
        self.ambiguous_first = ambiguous_first
        self._tool_model = tool_model or FakeToolModel()
        self.bad_brief_times = bad_brief_times
        self.fail_schemas = fail_schemas or set()
        self.calls: list[str] = []

    def tool_model(self, tools):
        return self._tool_model

    def structured(self, schema, messages, kind):
        name = schema.__name__
        self.calls.append(name)
        if name in self.fail_schemas:
            raise RuntimeError(f"forced failure for {name}")
        user = messages[-1].content
        handler = getattr(self, f"_{name}", None)
        if handler is None:
            raise RuntimeError(f"no fake for {name}")
        return handler(user, messages)

    # ---- handlers
    def _HiringRequest(self, user, messages):
        first = user.split("\n")[0]
        role, _, loc = first.partition(",")
        role, loc = role.strip(), loc.strip()
        if "software" in user.lower() and role.lower() == "engineer":
            role = "Software Engineer"
        country = {"bangalore": "in", "texas": "us", "nairobi": "ke", "austin": "us"}.get(loc.lower().split()[0] if loc else "", "us")
        return HiringRequest(role=role or None, location=loc or None, country_code=country,
                             currency="INR" if "inr" in user.lower() else None)

    def _ClarityAssessment(self, user, messages):
        if '"role": "Engineer"' in user:
            return ClarityAssessment(is_clear=False, ambiguities=["discipline"],
                                     questions=[ClarifyingQuestion(question="Which kind of engineer?", options=["Software", "Civil"])],
                                     assumptions_if_unanswered=["Software Engineer"])
        return ClarityAssessment(is_clear=True)

    def _SearchPlan(self, user, messages):
        import json
        req = json.loads(user)["request"]
        return SearchPlan(title_variants=[req["role"], f"{req['role']} II"], where=req["location"] or "",
                          country_code=req["country_code"] or "us", area_keywords=[(req["location"] or "").split(",")[0]])

    def _TitleVerdicts(self, user, messages):
        import json
        from scout.nodes.fetch import TitleVerdict, TitleVerdicts
        titles = json.loads(user)
        return TitleVerdicts(items=[TitleVerdict(title=t, verdict="relevant") for t in titles])

    def _BatchExtraction(self, user, messages):
        items = []
        ids = re.findall(r"\[id=([^\]]+)\]", user)
        blocks = user.split("\n\n")
        for pid, block in zip(ids, blocks):
            m = re.search(r"with (.+?)\. Rotational", block)
            skills = [s.strip() for s in m.group(1).split(",")] if m else []
            items.append(PostingExtraction(posting_id=pid, is_relevant=True, skills=skills))
        items.append(PostingExtraction(posting_id="invented-id", is_relevant=True, skills=["Cobol"]))
        return BatchExtraction(items=items, themes=[Theme(label="rotational shifts", posting_ids=ids)])

    def _SkillMap(self, user, messages):
        from scout.nodes.analyze import SkillMap
        return SkillMap(items=[])

    def _ThemeGroups(self, user, messages):
        from scout.nodes.analyze import ThemeGroups
        return ThemeGroups(groups=[])

    def _BriefDraft(self, user, messages):
        import json
        p = json.loads(user)
        refs = p["available_stat_refs"]
        n = refs["demand.n_analysed"]
        skill = p["top_skills"][0]
        sk = refs[f"skills:{skill}"]
        if self.bad_brief_times > 0:
            self.bad_brief_times -= 1
            return BriefDraft(summary="There are 98765 jobs. Great market.",
                              insights=[InsightDraft(statement="Made up 4242 number", dimension="demand", stat_ref="nope")] * 3,
                              recommended_job_title="X", lead_skills=p["top_skills"][:3],
                              outlook_rating="Competitive", outlook_reason="r")
        ins = [
            InsightDraft(statement=f"We analysed {n} relevant postings.", dimension="demand", stat_ref="demand.n_analysed"),
            InsightDraft(statement=f"{skill} appears in {sk['count']} postings ({sk['share'] * 100:.0f}%).", dimension="skills", stat_ref=f"skills:{skill}"),
            InsightDraft(statement=f"{refs['demand.pct_last_7d'] * 100:.0f}% were posted in the last 7 days.", dimension="demand", stat_ref="demand.pct_last_7d"),
        ]
        if "salary.median" in refs:
            ins.append(InsightDraft(statement=f"Median pay is {refs['salary.median']:,.0f} a year.", dimension="compensation", stat_ref="salary.median"))
        return BriefDraft(summary=f"Demand is steady with {n} relevant postings. Pay data is partial.",
                          insights=ins, recommended_job_title=p["common_titles"][0] if p["common_titles"] else "Data Analyst",
                          lead_skills=p["top_skills"][:3], outlook_rating=p["outlook_baseline"]["baseline_rating"],
                          outlook_reason="Based on the baseline signals.")
