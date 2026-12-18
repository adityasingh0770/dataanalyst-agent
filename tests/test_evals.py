import pytest

from analyst.evals.questions import QUESTIONS
from analyst.evals.scoring import results_match
from analyst.tools import QueryResult, run_query


def test_question_ids_unique_and_tiered():
    ids = [q["id"] for q in QUESTIONS]
    assert len(ids) == len(set(ids))
    assert {q["tier"] for q in QUESTIONS} == {1, 2, 3}


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q["id"])
def test_gold_sql_runs_and_returns_rows(q):
    res = run_query(q["gold"], max_rows=100_000)
    assert res.rows, f"{q['id']} gold SQL returned no rows"


def _r(cols, rows):
    return QueryResult(cols, rows, False)


def test_match_ignores_row_and_column_order_and_extra_columns():
    gold = _r(["category", "rev"], [("A", 1.004), ("B", 2.0)])
    cand = _r(["rev", "n", "category"], [(2.0, 9, "b "), (1.0, 7, "a")])
    assert results_match(gold, cand)


def test_mismatch_on_value_or_row_count():
    gold = _r(["x"], [(1,), (2,)])
    assert not results_match(gold, _r(["x"], [(1,), (3,)]))
    assert not results_match(gold, _r(["x"], [(1,)]))


def test_strict_match_rejects_a_full_ranking_for_a_top_one_question():
    """Why the headline metric is a judge on the answer text, not this strict match:
    an agent that runs the full ranking and names the winner finds the right data
    but does not reproduce the LIMIT 1 result set."""
    q = next(q for q in QUESTIONS if q["id"] == "q10")
    gold = run_query(q["gold"])
    ranking = run_query(
        "SELECT p.category, SUM(oi.quantity * oi.unit_price) AS rev "
        "FROM order_items oi JOIN orders o USING (order_id) JOIN products p USING (product_id) "
        "WHERE o.status <> 'canceled' AND year(o.order_date) = 2024 GROUP BY 1 ORDER BY rev DESC")
    assert ranking.rows[0][0] == gold.rows[0][0]
    assert not results_match(gold, ranking)


def test_percent_vs_fraction_is_a_miss():
    assert not results_match(_r(["p"], [(12.5,)]), _r(["p"], [(0.125,)]))
