"""Pure tool implementations. The MCP server is a thin wrapper around these.

Keeping them transport-free means they can be unit-tested directly and reused
by the eval harness without going through MCP.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import threading
from dataclasses import dataclass

import duckdb
import pandas as pd

from . import config
from .sqlguard import UnsafeSQL, validate


class ToolError(ValueError):
    """A problem the model can read and recover from."""


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]
    truncated: bool


def _connect() -> duckdb.DuckDBPyConnection:
    """Read-only connection with filesystem/network access switched off."""
    if not config.DB_PATH.exists():
        raise ToolError(f"Database not found at {config.DB_PATH}. Run: python -m analyst.data")
    con = duckdb.connect(str(config.DB_PATH), read_only=True)
    con.execute("SET enable_external_access=false")
    con.execute("SET lock_configuration=true")
    return con


def run_query(sql: str, max_rows: int = config.MAX_ROWS) -> QueryResult:
    try:
        sql = validate(sql)
    except UnsafeSQL as e:
        raise ToolError(f"Rejected: {e}") from e

    con = _connect()
    timer = threading.Timer(config.QUERY_TIMEOUT_S, con.interrupt)
    timer.start()
    try:
        cur = con.execute(sql)
        columns = [d[0] for d in cur.description]
        rows = cur.fetchmany(max_rows + 1)
    except duckdb.InterruptException as e:
        raise ToolError(f"Query exceeded the {config.QUERY_TIMEOUT_S}s time limit; simplify or aggregate it.") from e
    except duckdb.Error as e:
        raise ToolError(f"SQL error: {e}") from e
    finally:
        timer.cancel()
        con.close()
    return QueryResult(columns, rows[:max_rows], truncated=len(rows) > max_rows)


def _fmt(v) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, float):
        return f"{v:.2f}" if abs(v) >= 1 else f"{v:.4f}"
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()
    return str(v).replace("|", "\\|")


def to_markdown(res: QueryResult) -> str:
    if not res.rows:
        return f"(0 rows) columns: {', '.join(res.columns)}"
    lines = [
        "| " + " | ".join(res.columns) + " |",
        "| " + " | ".join("---" for _ in res.columns) + " |",
    ]
    lines += ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in res.rows]
    note = f"\n({len(res.rows)} rows shown"
    note += f"; truncated at {config.MAX_ROWS} - aggregate or add LIMIT/ORDER BY)" if res.truncated else ")"
    return "\n".join(lines) + note


# ---- schema discovery ------------------------------------------------------

def _table_names(con) -> list[str]:
    return [r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema='main' ORDER BY table_name").fetchall()]


def list_tables() -> str:
    con = _connect()
    try:
        out = []
        for t in _table_names(con):
            n = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            cols = con.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_name=? ORDER BY ordinal_position", [t]).fetchall()
            out.append(f"{t} ({n} rows): " + ", ".join(f"{c} {ty}" for c, ty in cols))
        return "\n".join(out)
    finally:
        con.close()


def describe_table(table: str) -> str:
    con = _connect()
    try:
        names = _table_names(con)
        if table not in names:  # allowlist: never interpolate unvalidated names
            raise ToolError(f"Unknown table '{table}'. Available: {', '.join(names)}")
        cols = con.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_name=? ORDER BY ordinal_position", [table]).fetchall()
        lines = [f"Table {table}:"]
        for col, ty in cols:
            line = f"  - {col} ({ty})"
            if ty == "VARCHAR":
                n = con.execute(f'SELECT COUNT(DISTINCT "{col}") FROM "{table}"').fetchone()[0]
                if n <= 12:
                    vals = [r[0] for r in con.execute(
                        f'SELECT DISTINCT "{col}" FROM "{table}" ORDER BY 1').fetchall()]
                    line += f" values: {vals}"
                else:
                    line += f" {n} distinct values"
            elif ty in ("DATE", "TIMESTAMP"):
                lo, hi = con.execute(f'SELECT MIN("{col}"), MAX("{col}") FROM "{table}"').fetchone()
                line += f" range: {lo} .. {hi}"
            lines.append(line)
        cur = con.execute(f'SELECT * FROM "{table}" LIMIT 3')
        sample = QueryResult([d[0] for d in cur.description], cur.fetchall(), False)
        lines.append("Sample rows:\n" + to_markdown(sample))
        return "\n".join(lines)
    finally:
        con.close()


# ---- charts ----------------------------------------------------------------

CHART_TYPES = ("bar", "line", "scatter", "pie")


def make_chart(sql: str, chart_type: str, x: str, y: str, title: str,
               color: str | None = None) -> str:
    """Run a guarded query and render a Plotly chart to an HTML file.

    The model chooses *what* to plot (a spec); it never supplies plotting code.
    """
    import plotly.express as px

    if chart_type not in CHART_TYPES:
        raise ToolError(f"chart_type must be one of {CHART_TYPES}")
    res = run_query(sql, max_rows=config.MAX_CHART_ROWS)
    for name, col in (("x", x), ("y", y), ("color", color)):
        if col is not None and col not in res.columns:
            raise ToolError(f"{name}='{col}' is not a column of the query. Columns: {res.columns}")
    if not res.rows:
        raise ToolError("The query returned no rows; nothing to plot.")

    df = pd.DataFrame(res.rows, columns=res.columns)
    for c in df.columns:  # DECIMAL arrives as Decimal objects; plot as float
        if df[c].map(lambda v: v.__class__.__name__ == "Decimal").any():
            df[c] = df[c].astype(float)

    if chart_type == "bar":
        fig = px.bar(df, x=x, y=y, color=color, title=title)
    elif chart_type == "line":
        fig = px.line(df, x=x, y=y, color=color, title=title, markers=True)
    elif chart_type == "scatter":
        fig = px.scatter(df, x=x, y=y, color=color, title=title)
    else:
        fig = px.pie(df, names=x, values=y, title=title)

    config.CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(f"{sql}|{chart_type}|{x}|{y}|{title}|{color}".encode()).hexdigest()[:8]
    path = config.CHARTS_DIR / f"chart_{digest}.html"
    fig.write_html(str(path), include_plotlyjs="cdn")
    return f"Chart saved to {path} ({len(df)} points plotted)."
