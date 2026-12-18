import pytest

from analyst import tools


def test_planted_fashion_drop_exists():
    """The eval depends on this pattern being in the data."""
    res = tools.run_query("""
        SELECT date_trunc('quarter', o.order_date) AS q, SUM(oi.quantity * oi.unit_price) AS rev
        FROM order_items oi JOIN orders o USING (order_id) JOIN products p USING (product_id)
        WHERE p.category = 'Fashion' AND o.status <> 'canceled'
        GROUP BY 1 ORDER BY 1""")
    revs = [float(r[1]) for r in res.rows]
    assert revs[-1] < 0.6 * revs[-2]


def test_row_limit_truncates():
    res = tools.run_query("SELECT * FROM order_items", max_rows=10)
    assert len(res.rows) == 10 and res.truncated


def test_describe_table_rejects_unknown_and_injection():
    with pytest.raises(tools.ToolError):
        tools.describe_table("orders; DROP TABLE orders")


def test_writes_blocked_even_if_guard_bypassed():
    con = tools._connect()
    with pytest.raises(Exception):
        con.execute("CREATE TABLE t (a INT)")
    with pytest.raises(Exception):
        con.execute("SELECT * FROM read_csv('x.csv')")


def test_chart_validates_columns():
    with pytest.raises(tools.ToolError):
        tools.make_chart("SELECT 1 AS a", "bar", "a", "missing", "t")
