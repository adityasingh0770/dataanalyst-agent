"""Runs the REAL agent loop (SDK tool runner + MCP client + MCP server subprocess)
against a scripted fake of the Messages API. No credentials, no cost.

It verifies what the live path depends on: request shape, tool_use -> MCP call ->
tool_result round trips, what the model sees when a tool errors, multi-turn
history, and token accounting. It does NOT verify model quality; that needs a
live run (analyst.evals.run).
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from analyst.agent import AnalystAgent


def tool_use(i, name, **inp):
    return {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": inp}


def text(t):
    return {"type": "text", "text": t}


class FakeAPI(BaseHTTPRequestHandler):
    script: list = []   # one (content, stop_reason) per expected request
    seen: list = []     # request bodies received

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeAPI.seen.append(body)
        content, stop = FakeAPI.script[len(FakeAPI.seen) - 1]
        data = json.dumps({
            "id": f"msg_{len(FakeAPI.seen)}", "type": "message", "role": "assistant",
            "model": body["model"], "content": content, "stop_reason": stop,
            "stop_sequence": None, "usage": {"input_tokens": 100, "output_tokens": 20},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def fake_api(monkeypatch):
    FakeAPI.script, FakeAPI.seen = [], []
    server = HTTPServer(("127.0.0.1", 0), FakeAPI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dummy-not-used")
    yield FakeAPI
    server.shutdown()


def last_tool_results(body) -> list[dict]:
    msg = body["messages"][-1]
    assert msg["role"] == "user"
    return [b for b in msg["content"] if b["type"] == "tool_result"]


async def test_full_loop_tools_history_and_accounting(fake_api):
    fake_api.script = [
        ([tool_use(1, "list_tables")], "tool_use"),
        ([tool_use(2, "run_sql", sql="SELECT COUNT(*) AS n FROM orders")], "tool_use"),
        ([text("There are 14205 orders.")], "end_turn"),
        ([text("Same as before: 14205.")], "end_turn"),
    ]
    async with AnalystAgent(provider="anthropic", max_steps=5) as agent:
        a = await agent.ask("How many orders are there?")

        assert a.text == "There are 14205 orders."
        assert [s.tool for s in a.steps] == ["list_tables", "run_sql"]
        assert a.sql_calls == ["SELECT COUNT(*) AS n FROM orders"]
        assert (a.input_tokens, a.output_tokens) == (300, 60)
        assert a.cost_usd == pytest.approx((300 * 4 + 60 * 20) / 1e6)
        assert a.stop_reason == "end_turn"

        # request shape: system prompt, MCP tools advertised, refusal fallback opted in
        first = fake_api.seen[0]
        assert "data analyst" in str(first["system"])
        assert {t["name"] for t in first["tools"]} == {"list_tables", "describe_table", "run_sql", "make_chart"}
        assert first.get("fallbacks") == "default"

        # tool results travelled through MCP and back into the next request
        assert "order_items" in json.dumps(last_tool_results(fake_api.seen[1]))
        assert "14205" in json.dumps(last_tool_results(fake_api.seen[2]))

        # second turn carries the first turn as plain-text history
        b = await agent.ask("And again?")
        assert b.text.startswith("Same as before")
        msgs = fake_api.seen[3]["messages"]
        assert msgs[0] == {"role": "user", "content": "How many orders are there?"}
        assert msgs[1] == {"role": "assistant", "content": "There are 14205 orders."}
        assert msgs[2]["content"] == "And again?"


async def test_model_sees_why_a_query_was_rejected(fake_api):
    fake_api.script = [
        ([tool_use(1, "run_sql", sql="DROP TABLE orders")], "tool_use"),
        ([text("I can only run read-only queries.")], "end_turn"),
    ]
    async with AnalystAgent(provider="anthropic", max_steps=5) as agent:
        a = await agent.ask("Delete all orders")
    (result,) = last_tool_results(fake_api.seen[1])
    assert result.get("is_error") is True
    assert "Only SELECT" in json.dumps(result)
    assert "read-only" in a.text


async def test_step_cap_ends_the_loop_without_a_final_answer(fake_api):
    fake_api.script = [([tool_use(i, "list_tables")], "tool_use") for i in range(1, 10)]
    async with AnalystAgent(provider="anthropic", max_steps=3) as agent:
        a = await agent.ask("loop forever")
    assert len(a.steps) == 3
    assert a.text.startswith("(No final answer")
