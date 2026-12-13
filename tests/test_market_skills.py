from scout.analysis.market_skills import clean_candidates, measure, mentions
from scout.schemas import Posting


class FakeCounter:
    def __init__(self, base, counts, fail=()):
        self.base, self.counts, self.fail, self.calls = base, counts, set(fail), []

    def count(self, title, where, country, phrase=None, max_days_old=30):
        self.calls.append(phrase)
        if phrase in self.fail:
            raise RuntimeError("boom")
        return self.base if phrase is None else self.counts.get(phrase, 0)


def _p(i, text):
    return Posting(id=str(i), title="Data Analyst", description=text)


def test_clean_candidates_dedupes_and_drops_short():
    assert clean_candidates(["SQL", "sql", "R", "Go", " Power BI ", "Excel", ".NET"]) == ["SQL", "Power BI", "Excel", ".NET"]


def test_mentions_respects_word_boundaries():
    assert mentions("We use SQL and Power BI daily", "power bi")
    assert not mentions("NoSQLish stack", "SQL")
    assert mentions("C++ and C# required", "C++")


def test_measure_computes_market_shares_and_evidence():
    fake = FakeCounter(60, {"SQL": 30, "Python": 15, "Tableau": 0})
    rel = [_p(1, "Strong SQL skills"), _p(2, "Python and SQL"), _p(3, "Excel")]
    base, stats, errs = measure(fake, "data analyst", "Bangalore", "in", 30, ["SQL", "Python", "Tableau"], rel)
    assert base == 60 and not errs
    assert [(s.skill, s.count, s.share) for s in stats] == [("SQL", 30, 0.5), ("Python", 15, 0.25)]
    assert stats[0].posting_ids == ["1", "2"]          # evidence = sample postings that mention it


def test_measure_skips_tiny_base_and_survives_errors():
    base, stats, _ = measure(FakeCounter(5, {"SQL": 3}), "x", "", "in", 30, ["SQL"], [])
    assert base == 5 and stats == []
    base, stats, errs = measure(FakeCounter(50, {"SQL": 20}, fail={"Excel"}), "x", "", "in", 30, ["SQL", "Excel"], [])
    assert [s.skill for s in stats] == ["SQL"] and len(errs) == 1
