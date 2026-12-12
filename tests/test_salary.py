"""Tests for scout.analysis.salary."""
import pytest

from scout.analysis.salary import (
    SalaryRecord,
    annualise,
    compute_salary_stats,
    detect_period,
    parse_salary_text,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("₹6-8 LPA", (600000, 800000, "year", "INR")),
        ("Rs 6 to 8 lakhs", (600000, 800000, "year", "INR")),
        ("$25 - $30 per hour", (25, 30, "hour", "USD")),
        ("$25-30/hr", (25, 30, "hour", "USD")),
        ("£40,000 - £45,000 per annum", (40000, 45000, "year", "GBP")),
        ("Rs 50,000 per month", (50000, 50000, "month", "INR")),
        ("₹50,000 per month", (50000, 50000, "month", "INR")),
        ("up to 120k", (120000, 120000, "unknown", None)),
        ("1,20,000 - 1,50,000 per month", (120000, 150000, "month", None)),
        ("€3,000 monthly", (3000, 3000, "month", "EUR")),
        ("USD 200 daily", (200, 200, "day", "USD")),
        ("$80k-$100k a year", (80000, 100000, "year", "USD")),
        ("INR 1.5 crore p.a.", (15000000, 15000000, "year", "INR")),
        ("£900 per week", (900, 900, "week", "GBP")),
    ],
)
def test_parse_salary_text(text, expected):
    assert parse_salary_text(text) == expected


@pytest.mark.parametrize("text", ["competitive salary", "", "negotiable"])
def test_parse_garbage(text):
    assert parse_salary_text(text) == (None, None, "unknown", None)


def test_detect_period():
    assert detect_period(25, "USD") == "hour"
    assert detect_period(800, "USD") == "day"
    assert detect_period(5000, "GBP") == "month"
    assert detect_period(80000, "USD") == "year"
    assert detect_period(500, "INR") == "hour"
    assert detect_period(5000, "INR") == "day"
    assert detect_period(50000, "INR") == "month"
    assert detect_period(600000, "INR") == "year"
    assert detect_period(25, "USD", "year") == "year"
    assert annualise(25, "hour") == 52000


def rec(i, lo, hi=None, **kw):
    return SalaryRecord(str(i), lo, hi if hi is not None else lo, kw.pop("is_predicted", False), **kw)


def test_predicted_excluded():
    recs = [rec(1, 90000, is_predicted=True), rec(2, 100000), rec(3, 120000)]
    s = compute_salary_stats(recs, "USD", 3)
    assert s.n_predicted_excluded == 1
    assert s.n_disclosed == 2
    assert s.evidence_ids == ["2", "3"]
    assert s.median == 110000
    assert any("estimated" in n for n in s.notes)
    assert any("no salary band" in n for n in s.notes)


def test_predicted_with_text_uses_text():
    r = SalaryRecord("1", 50000, 50000, True, text="$90,000 - $110,000 per year")
    s = compute_salary_stats([r], "USD", 1)
    assert s.n_predicted_excluded == 0
    assert s.n_from_text == 1
    assert s.median == 100000


def test_hourly_converted():
    s = compute_salary_stats([rec(1, 25, period_hint="hour")], "USD", 1)
    assert s.median == 52000
    assert s.n_period_converted == 1
    assert any("converted to annual" in n for n in s.notes)
    # also via magnitude heuristic
    assert compute_salary_stats([rec(1, 25)], "USD", 1).median == 52000


def test_text_period_and_other_currency():
    recs = [
        SalaryRecord("1", None, None, False, text="Rs 50,000 per month"),
        SalaryRecord("2", None, None, False, text="£40,000 per annum"),
    ]
    s = compute_salary_stats(recs, "INR", 2)
    assert s.n_disclosed == 1
    assert s.median == 600000
    assert s.n_other_currency_dropped == 1


def test_outlier_dropped():
    recs = [rec(i, 90000 + i * 1000) for i in range(9)] + [rec(99, 900000)]
    s = compute_salary_stats(recs, "USD", 10)
    assert s.n_outliers_dropped == 1
    assert "99" not in s.evidence_ids
    assert s.n_disclosed == 9
    assert s.disclosure_share == 0.9


def test_sanity_bounds():
    s = compute_salary_stats([rec(1, 20000000, period_hint="year"), rec(2, 100000)], "USD", 2)
    assert s.n_outliers_dropped == 1
    assert s.median == 100000


def test_empty_input():
    s = compute_salary_stats([], "USD", 0)
    assert s.median is None and s.p25 is None and s.p75 is None
    assert s.n_disclosed == 0
    assert s.disclosure_share == 0.0


def test_zero_postings_with_records_no_zero_division():
    s = compute_salary_stats([rec(1, 100000)], "USD", 0)
    assert s.disclosure_share == 0.0
    assert s.median == 100000


def test_pay_text_must_be_verbatim():
    from scout.nodes.analyze import _verbatim_pay
    assert _verbatim_pay("$50-60/hr", "Pay:  $50-60/hr DOE") == "$50-60/hr"
    assert _verbatim_pay("USD 100000-120000", "no pay mentioned") is None
    assert _verbatim_pay(None, "x") is None
