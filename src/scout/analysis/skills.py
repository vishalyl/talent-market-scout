"""Deterministic skill canonicalisation and counting (no LLM)."""
from __future__ import annotations

import re

from scout.schemas import SkillStat

# canonical name -> variants (lowercase). The canonical name itself is added automatically.
_GROUPS: dict[str, list[str]] = {
    # ---- data
    "SQL": ["sql", "t-sql", "tsql", "pl/sql", "plsql", "sql queries", "sql server integration services"],
    "MySQL": ["mysql", "my sql"],
    "PostgreSQL": ["postgres", "postgresql", "psql", "postgre sql", "postgres sql"],
    "SQL Server": ["ms sql", "sql server", "mssql", "ms sql server", "microsoft sql server"],
    "Oracle": ["oracle", "oracle db", "oracle database"],
    "MongoDB": ["mongodb", "mongo", "mongo db"],
    "Excel": ["excel", "ms excel", "advanced excel", "microsoft excel", "ms-excel", "excel vba"],
    "Power BI": ["power bi", "powerbi", "pbi", "microsoft power bi", "power-bi"],
    "Tableau": ["tableau", "tableau desktop"],
    "Looker": ["looker", "looker studio", "lookml"],
    "Python": ["python", "python3", "python 3", "python programming"],
    "R": ["r", "r programming", "r language"],
    "SAS": ["sas", "sas programming"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "TensorFlow": ["tensorflow", "tensor flow"],
    "PyTorch": ["pytorch", "torch"],
    "Spark": ["spark", "pyspark", "apache spark"],
    "Hadoop": ["hadoop", "apache hadoop", "hdfs"],
    "Kafka": ["kafka", "apache kafka"],
    "Airflow": ["airflow", "apache airflow"],
    "dbt": ["dbt", "data build tool"],
    "Snowflake": ["snowflake", "snowflake db"],
    "BigQuery": ["bigquery", "google bigquery", "big query"],
    "Redshift": ["redshift", "amazon redshift", "aws redshift"],
    "Databricks": ["databricks"],
    "Statistics": ["statistics", "statistical analysis", "statistical modeling", "statistical modelling", "stats"],
    "Machine Learning": ["machine learning", "ml", "machine-learning"],
    "Deep Learning": ["deep learning"],
    "NLP": ["nlp", "natural language processing"],
    "ETL": ["etl", "elt", "etl/elt", "elt/etl", "data pipelines", "data pipeline"],
    "Data Visualization": ["data visualization", "data visualisation", "dataviz", "data viz", "data visualization tools"],
    "A/B Testing": ["a/b testing", "ab testing", "a/b test", "a b testing", "split testing"],
    "Data Modeling": ["data modeling", "data modelling"],
    "Data Warehousing": ["data warehousing", "data warehouse", "dwh"],
    "Google Analytics": ["google analytics", "ga4"],
    # ---- software
    "JavaScript": ["javascript", "js", "java script", "ecmascript", "es6"],
    "TypeScript": ["typescript", "ts", "type script"],
    "React": ["react", "react.js", "reactjs", "react js"],
    "Angular": ["angular", "angularjs", "angular.js"],
    "Vue.js": ["vue", "vue.js", "vuejs"],
    "Node.js": ["node", "node.js", "nodejs", "node js"],
    "Java": ["java", "core java", "java 8"],
    "C": ["c"],
    "C#": ["c#", "csharp", "c sharp"],
    "C++": ["c++", "cpp"],
    "Go": ["go", "golang"],
    "Rust": ["rust"],
    "Ruby": ["ruby"],
    "Ruby on Rails": ["rails", "ruby on rails", "ror"],
    "PHP": ["php"],
    "Swift": ["swift"],
    "Kotlin": ["kotlin"],
    "Scala": ["scala"],
    ".NET": [".net", "dotnet", ".net core", "asp.net", "dot net"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi", "fast api"],
    "Spring Boot": ["spring", "spring boot", "springboot", "spring framework"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "GCP": ["gcp", "google cloud", "google cloud platform"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Terraform": ["terraform"],
    "Ansible": ["ansible"],
    "Jenkins": ["jenkins"],
    "CI/CD": ["ci/cd", "cicd", "ci cd", "continuous integration", "ci-cd"],
    "Git": ["git", "github", "gitlab", "bitbucket"],
    "Linux": ["linux", "unix", "linux/unix"],
    "REST APIs": ["rest", "rest api", "rest apis", "restful", "restful api", "restful apis", "web apis"],
    "GraphQL": ["graphql"],
    "Microservices": ["microservices", "micro services", "microservice"],
    "Agile": ["agile", "scrum", "agile methodologies", "agile/scrum", "kanban"],
    "Jira": ["jira", "atlassian jira"],
    "HTML/CSS": ["html", "css", "html5", "css3", "html/css"],
    "Redis": ["redis"],
    "Elasticsearch": ["elasticsearch", "elastic search"],
    "Selenium": ["selenium"],
    "Unit Testing": ["unit testing", "unit tests"],
    "DevOps": ["devops", "dev ops"],
    "Cybersecurity": ["cybersecurity", "cyber security", "information security", "infosec"],
    # ---- engineering
    "AutoCAD": ["autocad", "auto cad"],
    "SolidWorks": ["solidworks", "solid works"],
    "Revit": ["revit", "autodesk revit"],
    "MATLAB": ["matlab"],
    "PLC": ["plc", "plcs", "plc programming"],
    "CATIA": ["catia"],
    "ANSYS": ["ansys"],
    "Civil 3D": ["civil 3d", "civil3d", "autocad civil 3d"],
    "GD&T": ["gd&t", "gdt", "geometric dimensioning and tolerancing"],
    "SCADA": ["scada"],
    "Six Sigma": ["six sigma", "lean six sigma", "6 sigma"],
    "Lean Manufacturing": ["lean manufacturing", "lean"],
    "CAD": ["cad", "computer aided design"],
    "Primavera": ["primavera", "primavera p6"],
    "STAAD Pro": ["staad pro", "staad.pro", "staad"],
    # ---- business / soft
    "Communication": ["communication", "communication skills", "verbal communication", "written communication",
                      "excellent communication", "good communication skills"],
    "Stakeholder Management": ["stakeholder management", "stakeholder engagement"],
    "Project Management": ["project management", "project planning"],
    "Leadership": ["leadership", "leadership skills", "team leadership"],
    "Problem Solving": ["problem solving", "problem-solving", "analytical skills", "analytical thinking"],
    "Teamwork": ["teamwork", "team player", "collaboration"],
    "Time Management": ["time management"],
    "Salesforce": ["salesforce", "salesforce.com", "sfdc"],
    "SAP": ["sap", "sap erp"],
    "CRM": ["crm", "crm software", "customer relationship management"],
    "ERP": ["erp", "enterprise resource planning"],
    "B2B Sales": ["b2b sales", "b2b", "business to business sales"],
    "Negotiation": ["negotiation", "negotiation skills", "negotiating"],
    "Customer Service": ["customer service", "customer support", "client service"],
    "Lead Generation": ["lead generation", "lead gen"],
    "Budgeting": ["budgeting", "budget management"],
    "Forecasting": ["forecasting"],
    "Financial Analysis": ["financial analysis", "financial modeling", "financial modelling"],
    "Accounting": ["accounting", "bookkeeping"],
    "QuickBooks": ["quickbooks", "quick books"],
    "Microsoft Office": ["microsoft office", "ms office", "office 365", "microsoft office suite", "ms word", "word"],
    "PowerPoint": ["powerpoint", "ms powerpoint", "power point"],
    "SEO": ["seo", "search engine optimization", "search engine optimisation"],
    "SEM": ["sem", "google ads", "adwords", "ppc"],
    "Social Media": ["social media", "social media marketing", "smm"],
    "Content Marketing": ["content marketing", "content creation"],
    "Copywriting": ["copywriting"],
    "Recruiting": ["recruiting", "recruitment", "talent acquisition", "sourcing"],
    "HRIS": ["hris", "workday", "hr systems"],
    "Adobe Photoshop": ["photoshop", "adobe photoshop"],
    "Figma": ["figma"],
    "UX Design": ["ux", "ux design", "user experience", "ui/ux", "ui ux"],
    # ---- healthcare
    "BLS": ["bls", "basic life support"],
    "ACLS": ["acls", "advanced cardiac life support"],
    "PALS": ["pals", "pediatric advanced life support"],
    "RN License": ["rn license", "registered nurse license", "rn licence", "registered nurse licence", "active rn license"],
    "EHR/EMR": ["emr", "ehr", "epic", "emr/ehr", "ehr/emr", "electronic health records",
                "electronic medical records", "cerner", "epic systems"],
    "Patient Care": ["patient care", "direct patient care"],
    "HIPAA": ["hipaa"],
    "Phlebotomy": ["phlebotomy"],
    "Medical Coding": ["medical coding", "icd-10", "icd 10", "cpt coding"],
    "Triage": ["triage"],
    "Critical Care": ["critical care", "icu"],
}

SKILL_ALIASES: dict[str, str] = {}
for _canon, _variants in _GROUPS.items():
    SKILL_ALIASES[_canon.lower()] = _canon
    for _v in _variants:
        SKILL_ALIASES[_v.lower()] = _canon

_JUNK = {
    "skills", "skill", "experience", "etc", "etc.", "others", "other", "and", "or", "the", "various",
    "tools", "knowledge", "ability", "abilities", "strong", "good", "excellent", "years", "n/a", "na",
    "none", "more", "related", "and more", "similar", "general", "relevant", "requirements",
}

_VERSION_RE = re.compile(r"\s+(?:v\s?\d+(?:\.\d+)*|\d+(?:\.\d+)*|(?:19|20)\d\d)$")
_TRAIL_PUNCT = " .,;:!?)]}\"'"
_LEAD_PUNCT = " ([{\"'-*•"


def _norm(raw: str) -> str:
    s = (raw or "").strip().strip(_LEAD_PUNCT) if raw else ""
    s = s.rstrip(_TRAIL_PUNCT)
    return re.sub(r"\s+", " ", s).lower()


def _lookup(key: str, extra_map: dict[str, str] | None) -> str | None:
    if extra_map:
        hit = extra_map.get(key)
        if hit:
            return hit
    return SKILL_ALIASES.get(key)


def _resolve(key: str, extra_map: dict[str, str] | None) -> str | None:
    hit = _lookup(key, extra_map)
    if hit:
        return hit
    # version suffix (' 3', ' v2', ' 2019') only when the base is a known skill
    m = _VERSION_RE.search(key)
    if m:
        return _lookup(key[: m.start()].rstrip(), extra_map)
    return None


def _is_junk(key: str) -> bool:
    if not key:
        return True
    if len(key) < 2 and key not in ("r", "c"):
        return True
    return key in _JUNK


def _tidy(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw.strip().strip(_LEAD_PUNCT).rstrip(_TRAIL_PUNCT))
    out = []
    for tok in s.split(" "):
        if tok.isupper() and len(tok) <= 4:
            out.append(tok)
        else:
            out.append(tok[:1].upper() + tok[1:].lower())
    return " ".join(out)


def canonicalize(raw: str, extra_map: dict[str, str] | None = None) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    key = _norm(raw)
    if _is_junk(key):
        return None
    extra = {k.strip().lower(): v for k, v in extra_map.items()} if extra_map else None
    hit = _resolve(key, extra)
    if hit:
        return hit
    tidy = _tidy(raw)
    return tidy or None


def unknown_skills(raw_skills: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in raw_skills or []:
        if not isinstance(raw, str):
            continue
        key = _norm(raw)
        if _is_junk(key) or key in seen:
            continue
        seen.add(key)
        if _resolve(key, None) is None:
            out.append(raw.strip())
    return out


def count_skills(
    per_posting: dict[str, list[str]],
    n_postings: int,
    extra_map: dict[str, str] | None = None,
    top_n: int = 15,
) -> list[SkillStat]:
    extra = {k.strip().lower(): v for k, v in extra_map.items()} if extra_map else None
    ids_by_skill: dict[str, set[str]] = {}
    for pid, raws in (per_posting or {}).items():
        for raw in raws or []:
            canon = canonicalize(raw, extra)
            if canon:
                ids_by_skill.setdefault(canon, set()).add(pid)
    stats = [
        SkillStat(
            skill=name,
            count=len(ids),
            share=round(len(ids) / n_postings, 3) if n_postings else 0.0,
            posting_ids=sorted(ids),
        )
        for name, ids in ids_by_skill.items()
    ]
    stats.sort(key=lambda s: (-s.count, s.skill))
    return stats[:top_n]
