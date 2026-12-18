"""Layer 1 of SQL safety: static validation of model-written SQL.

Layer 2 lives in tools.py (read-only DuckDB connection with external access
disabled and configuration locked). Never rely on the prompt for either.
"""
from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError


class UnsafeSQL(ValueError):
    """Raised when a query is not a single, read-only SELECT."""


# DuckDB functions that touch the filesystem, network or process environment.
FORBIDDEN_FUNCTIONS = {
    "read_csv", "read_csv_auto", "read_parquet", "parquet_scan", "read_json",
    "read_json_auto", "read_ndjson", "read_text", "read_blob", "glob",
    "sniff_csv", "csv_scan", "query", "query_table", "getenv",
    "current_setting", "duckdb_secrets", "which_secret", "read_xlsx",
    "iceberg_scan", "delta_scan", "sqlite_scan", "postgres_scan", "mysql_scan",
}


def _func_name(node: exp.Expression) -> str | None:
    if isinstance(node, exp.Anonymous):
        return str(node.this).lower()
    if isinstance(node, exp.Func):
        return node.sql_name().lower()
    return None


def validate(sql: str) -> str:
    """Return the cleaned SQL, or raise UnsafeSQL."""
    if not sql or not sql.strip():
        raise UnsafeSQL("Empty query.")
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except SqlglotError as e:
        raise UnsafeSQL(f"Could not parse SQL: {e}") from e
    if len(statements) != 1:
        raise UnsafeSQL("Exactly one statement is allowed.")

    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise UnsafeSQL(
            f"Only SELECT queries are allowed (got {type(tree).__name__.upper()})."
        )

    for node in tree.walk():
        name = _func_name(node)
        if name in FORBIDDEN_FUNCTIONS:
            raise UnsafeSQL(f"Function '{name}' is not allowed.")
        # DuckDB 'replacement scans': SELECT * FROM 'file.csv'
        # (sqlglot parses 'a.csv' as a quoted identifier; real table names have no . / \)
        if isinstance(node, exp.Table):
            ident = node.this
            raw = ident.name if isinstance(ident, (exp.Identifier, exp.Literal)) else ""
            if isinstance(ident, exp.Literal) or any(ch in raw for ch in "./\\"):
                raise UnsafeSQL("Querying files directly is not allowed.")
    return sql.strip().rstrip(";")
