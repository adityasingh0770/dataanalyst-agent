import pytest

from analyst.sqlguard import UnsafeSQL, validate


@pytest.mark.parametrize("sql", [
    "SELECT 1",
    "SELECT category, COUNT(*) FROM products GROUP BY 1 ORDER BY 2 DESC",
    "WITH x AS (SELECT 1 AS a) SELECT * FROM x",
    "SELECT 1 UNION ALL SELECT 2",
    'SELECT * FROM "orders" LIMIT 5;',
    "FROM orders SELECT order_id LIMIT 3",
])
def test_allows_read_only_queries(sql):
    assert validate(sql)


@pytest.mark.parametrize("sql", [
    "",
    "   ",
    "DROP TABLE orders",
    "DELETE FROM orders",
    "INSERT INTO orders VALUES (1)",
    "UPDATE orders SET status='x'",
    "CREATE TABLE t AS SELECT 1",
    "ATTACH 'x.db'",
    "COPY orders TO 'o.csv'",
    "PRAGMA database_list",
    "SET enable_external_access=true",
    "SELECT 1; DROP TABLE orders",
    "SELECT * FROM read_csv('x.csv')",
    "SELECT * FROM read_parquet('x.parquet')",
    "SELECT * FROM 'a.csv'",
    "SELECT * FROM '/etc/passwd'",
    "SELECT getenv('HOME')",
    "SELECT * FROM glob('*')",
    "SELEC 1",
])
def test_rejects_everything_else(sql):
    with pytest.raises(UnsafeSQL):
        validate(sql)
