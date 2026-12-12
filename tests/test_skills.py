from scout.analysis.skills import SKILL_ALIASES, canonicalize, count_skills, unknown_skills


def test_alias_count():
    assert len(SKILL_ALIASES) >= 150


def test_postgres_variants_merge():
    assert {canonicalize(x) for x in ["Postgres", "PostgreSQL", "psql"]} == {"PostgreSQL"}


def test_specials():
    assert canonicalize("Go") == "Go"
    assert canonicalize("golang") == "Go"
    assert canonicalize("C#") == "C#"
    assert canonicalize("R") == "R"
    assert canonicalize("k8s") == "Kubernetes"
    assert canonicalize("Python 3") == "Python"
    assert canonicalize("Excel 2019") == "Excel"
    assert canonicalize("Node.js.") == "Node.js"


def test_junk():
    for j in ["", "  ", "x", "skills", "Experience", "etc.", "others", None]:
        assert canonicalize(j) is None


def test_unknown_title_case():
    assert canonicalize("xyz tool") == "Xyz Tool"
    assert canonicalize("ABC framework") == "ABC Framework"


def test_extra_map():
    assert canonicalize("Foo Bar", {"foo bar": "FooBar"}) == "FooBar"


def test_unknown_skills():
    out = unknown_skills(["SQL", "xyz tool", "xyz tool", "skills", "Python 3"])
    assert out == ["xyz tool"]


def test_count_once_per_posting_and_share():
    pp = {"a": ["Postgres", "PostgreSQL", "Python"], "b": ["psql", "etc"], "c": ["Python 3"]}
    stats = count_skills(pp, 4)
    by = {s.skill: s for s in stats}
    assert by["PostgreSQL"].count == 2 and by["PostgreSQL"].posting_ids == ["a", "b"]
    assert by["PostgreSQL"].share == 0.5
    assert by["Python"].count == 2
    assert [s.skill for s in stats] == ["PostgreSQL", "Python"]


def test_zero_postings_and_top_n():
    assert count_skills({"a": ["SQL"]}, 0)[0].share == 0.0
    assert len(count_skills({"a": ["SQL", "Python", "Excel"]}, 1, top_n=2)) == 2
