"""Checks the agent's MCP wiring without calling the Claude API: a dummy key is
enough because nothing here sends a request to Anthropic."""
import pytest

from analyst.agent import AnalystAgent


@pytest.fixture(autouse=True)
def dummy_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dummy-not-used")


async def test_agent_exposes_mcp_tools_as_claude_tools():
    async with AnalystAgent(provider="anthropic") as agent:
        assert set(agent.tool_names) == {"list_tables", "describe_table", "run_sql", "make_chart"}
        run_sql = next(t for t in agent.backend.tools if t.name == "run_sql")
        schema = run_sql.to_dict()
        assert schema["name"] == "run_sql"
        assert "sql" in schema["input_schema"]["properties"]


async def test_tool_call_through_sdk_wrapper_and_error_visibility():
    async with AnalystAgent(provider="anthropic") as agent:
        run_sql = next(t for t in agent.backend.tools if t.name == "run_sql")
        ok = await run_sql.call({"sql": "SELECT COUNT(*) AS n FROM orders"})
        assert "n" in str(ok)

        # What does the model see when SQL is rejected? Either an exception
        # (the runner turns it into an is_error tool_result) or error text.
        try:
            bad = await run_sql.call({"sql": "DROP TABLE orders"})
        except Exception as e:  # noqa: BLE001
            assert "Only SELECT" in str(e)
        else:
            assert "Only SELECT" in str(bad)
