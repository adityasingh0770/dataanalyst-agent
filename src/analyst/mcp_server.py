"""MCP server exposing the analyst tools.

Usable from the bundled agent (agent.py), Claude Desktop, Claude Code, or any
other MCP client. All safety checks live here so every client gets them.

Run directly (stdio):  python -m analyst.mcp_server
"""
from __future__ import annotations

import functools
from collections.abc import Callable

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as McpToolError

from . import tools

mcp = MCPServer(
    "data-analyst",
    log_level="WARNING",  # a rejected or failing query is routine: the model reads it and retries
    instructions=(
        "Read-only analytics over an e-commerce DuckDB database. Call list_tables "
        "first, describe_table for details, run_sql to query (SELECT only), and "
        "make_chart to visualise."
    ),
)


def expose(fn: Callable[..., str]) -> Callable[..., str]:
    """Register fn as an MCP tool and pass anticipated failures to the model.

    MCP 2.x hides the text of unexpected exceptions from the client. Our own
    ToolError (bad SQL, rejected query, timeout) is exactly what the model
    needs to read in order to fix its query, so re-raise it as MCP's ToolError,
    whose message is delivered with is_error=true.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except tools.ToolError as e:
            raise McpToolError(str(e)) from e

    return mcp.tool()(wrapper)


@expose
def list_tables() -> str:
    """List every table with its row count and column names/types. Call this first."""
    return tools.list_tables()


@expose
def describe_table(table: str) -> str:
    """Describe one table: column types, allowed values for low-cardinality text
    columns, date ranges, and 3 sample rows. Use it to learn exact category and
    status spellings before filtering."""
    return tools.describe_table(table)


@expose
def run_sql(sql: str) -> str:
    """Run ONE read-only DuckDB SELECT query and return the rows as a markdown table.
    At most 100 rows are returned, so aggregate in SQL. On an error the message
    explains what to fix; correct the query and try again."""
    return tools.to_markdown(tools.run_query(sql))


@expose
def make_chart(sql: str, chart_type: str, x: str, y: str, title: str,
               color: str | None = None) -> str:
    """Render a chart from a SELECT query to an HTML file and return its path.
    chart_type is one of: bar, line, scatter, pie. x and y (and optional color)
    must be column names in the query result. For pie, x is the label column and
    y the value column."""
    return tools.make_chart(sql, chart_type, x, y, title, color)


@mcp.resource("schema://overview")
def schema_overview() -> str:
    """Tables, row counts and columns of the database."""
    return tools.list_tables()


def main() -> None:
    mcp.run()  # stdio transport


if __name__ == "__main__":
    main()
