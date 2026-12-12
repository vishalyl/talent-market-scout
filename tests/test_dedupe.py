from scout.analysis.dedupe import (display_company, fingerprint, is_agency, merge_postings,
                                   normalize_company, normalize_title, top_employers)
from scout.schemas import Posting


def P(id, title="Data Analyst", company="Acme Inc", location="Austin, Texas", description=""):
    return Posting(id=id, title=title, company=company, location=location, description=description)


def test_normalize():
    assert normalize_company("Acme Pvt Ltd") == "acme"
    assert normalize_company("ACME, Inc.") == "acme"
    assert normalize_company("Foo Technologies Limited") == "foo technologies"
    assert normalize_company(None) == ""
    assert display_company("Acme Private Limited") == "Acme"
    assert normalize_title("Senior Data Analyst (Remote) - II") == "data analyst"


def test_merge_by_id():
    out = merge_postings([P("1")], [P("1", title="Other", company="Zed")])
    assert [p.id for p in out] == ["1"]


def test_merge_by_fingerprint():
    out = merge_postings([P("1", title="Senior Data Analyst")], [P("2", title="Data Analyst")])
    assert len(out) == 1
    assert fingerprint(P("1", title="Senior Data Analyst")) == fingerprint(P("2"))


def test_merge_by_description():
    d = "We are hiring a great person to do things. " * 10
    a = P("1", title="Analyst A", location="Dallas", description=d)
    b = P("2", title="Analyst B", location="Houston", description=d)
    assert len(merge_postings([a], [b])) == 2 - 1
    c = P("3", title="Analyst C", company="Other", location="Houston", description=d)
    assert len(merge_postings([a], [c])) == 2


def test_none_and_dicts():
    assert merge_postings(None, None) == []
    out = merge_postings(None, [{"id": "9", "title": "X"}])
    assert out[0].id == "9"
    assert len(merge_postings([P("1")], None)) == 1
    assert len(merge_postings([{"id": "1", "title": "X"}], [{"id": "1", "title": "Y"}])) == 1


def test_within_new_dedupe_and_order():
    out = merge_postings([P("1", title="A", company="X")], [P("2", title="B", company="Y"), P("3", title="B", company="Y")])
    assert [p.id for p in out] == ["1", "2"]


def test_agency():
    assert is_agency("Randstad USA")
    assert is_agency("Robert Half")
    assert is_agency("ABC Staffing Solutions")
    assert is_agency("Hays plc")
    assert not is_agency("Tata Consultancy Services")
    assert not is_agency("Hayseed Farms")
    assert not is_agency(None)


def test_top_employers():
    ps = [P("1", company="Acme Inc"), P("2", company="ACME"), P("3", company="Beta LLC"),
          P("4", company=None), P("5", company="Randstad")]
    out = top_employers(ps)
    assert out[0].count == 2 and out[0].name in ("Acme", "ACME")
    assert any(e.name == "Randstad" and e.is_agency for e in out)
    assert len(out) == 3
