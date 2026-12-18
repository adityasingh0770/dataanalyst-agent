"""End-to-end MCP test: spawn the real server over stdio and call it as a client.
No API key needed. One server process is shared by all tests via a single
session, opened and closed inside one task (anyio requires that)."""
import sys
from contextlib import asynccontextmanager

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

EXPECTED_TOOLS = {"list_tables", "describe_table", "run_sql", "make_chart"}


@asynccontextmanager
async def open_session():
    params = StdioServerParameters(command=sys.executable, args=["-m", "analyst.mcp_server"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as s:
            await s.initialize()
            yield s


def _text(result) -> str:
    return "".join(getattr(c, "text", "") for c in result.content)


async def test_mcp_server_end_to_end():
    async with open_session() as s:
        # tools are discoverable
        tools = await s.list_tools()
        assert {t.name for t in tools.tools} == EXPECTED_TOOLS

        # a valid query returns a markdown table
        res = await s.call_tool("run_sql", {"sql": "SELECT COUNT(*) AS n FROM orders"})
        assert not res.is_error and "| n |" in _text(res)

        # a write is rejected, and the model can read why
        res = await s.call_tool("run_sql", {"sql": "DROP TABLE orders"})
        assert res.is_error and "Only SELECT" in _text(res)

        # a SQL mistake yields an actionable message (so the agent can self-correct)
        res = await s.call_tool("run_sql", {"sql": "SELECT nope FROM orders"})
        assert res.is_error and "nope" in _text(res)

        # charts are rendered server-side from a spec
        res = await s.call_tool("make_chart", {
            "sql": "SELECT status, COUNT(*) AS n FROM orders GROUP BY 1",
            "chart_type": "bar", "x": "status", "y": "n", "title": "Orders by status"})
        assert not res.is_error, _text(res)
        assert "Chart saved to" in _text(res)

        # schema is also exposed as an MCP resource
        res = await s.read_resource("schema://overview")
        assert "order_items" in "".join(getattr(c, "text", "") for c in res.contents)
