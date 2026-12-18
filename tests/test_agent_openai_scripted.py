"""The OpenAI-compatible backend (OpenAI, Gemini, Groq, OpenRouter, Ollama, vLLM, ...)
driven against a scripted fake Chat Completions server. No credentials, no cost."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from analyst.agent import AnalystAgent


def tool_call(i, name, **args):
    return {"id": f"call_{i}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


class FakeChat(BaseHTTPRequestHandler):
    script: list = []   # one assistant message dict per expected request
    seen: list = []
    paths: list = []
    auth: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeChat.auth.append(self.headers.get("Authorization"))
        FakeChat.seen.append(body)
        FakeChat.paths.append(self.path)
        message = FakeChat.script[len(FakeChat.seen) - 1]
        if message.get("__status"):
            data = json.dumps({"error": {"message": "model not found", "code": message["__status"]}}).encode()
            self.send_response(message["__status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        calls = bool(message.get("tool_calls"))
        data = json.dumps({
            "id": f"chatcmpl-{len(FakeChat.seen)}", "object": "chat.completion", "created": 0,
            "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": None, **message},
                         "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def fake_chat(monkeypatch):
    FakeChat.script, FakeChat.seen, FakeChat.paths, FakeChat.auth = [], [], [], []
    server = HTTPServer(("127.0.0.1", 0), FakeChat)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    # a generic OpenAI-compatible server, selected only through the environment
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "ANALYST_PROVIDER", "ANALYST_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ANALYST_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("ANALYST_MODEL", "some-model")
    yield FakeChat
    server.shutdown()


def tool_msgs(body):
    return [m for m in body["messages"] if m["role"] == "tool"]


async def test_openai_compatible_loop(fake_chat):
    fake_chat.script = [
        {"tool_calls": [tool_call(1, "list_tables")]},
        {"tool_calls": [tool_call(2, "run_sql", sql="SELECT COUNT(*) AS n FROM orders")]},
        {"content": "There are 14205 orders."},
        {"content": "Still 14205."},
    ]
    async with AnalystAgent(max_steps=5) as agent:
        assert agent.provider == "custom" and agent.model == "some-model"
        a = await agent.ask("How many orders are there?")

        assert a.text == "There are 14205 orders."
        assert [s.tool for s in a.steps] == ["list_tables", "run_sql"]
        assert a.sql_calls == ["SELECT COUNT(*) AS n FROM orders"]
        assert (a.input_tokens, a.output_tokens) == (300, 60)
        assert a.cost_usd is None          # unknown model: no price, no made-up number
        assert set(fake_chat.paths) == {"/v1/chat/completions"}

        first = fake_chat.seen[0]
        assert first["messages"][0]["role"] == "system" and "data analyst" in first["messages"][0]["content"]
        assert {t["function"]["name"] for t in first["tools"]} == {
            "list_tables", "describe_table", "run_sql", "make_chart"}
        chart = next(t for t in first["tools"] if t["function"]["name"] == "make_chart")["function"]
        assert chart["parameters"]["properties"]["color"] == {"type": "string"}   # simplified for strict servers
        assert "title" in chart["parameters"]["properties"]

        # tool results came back through MCP, tied to the right call ids
        assert "order_items" in tool_msgs(fake_chat.seen[1])[-1]["content"]
        assert tool_msgs(fake_chat.seen[2])[-1]["tool_call_id"] == "call_2"
        assert "14205" in tool_msgs(fake_chat.seen[2])[-1]["content"]

        b = await agent.ask("And again?")
        assert b.text == "Still 14205."
        msgs = fake_chat.seen[3]["messages"]
        assert msgs[1] == {"role": "user", "content": "How many orders are there?"}
        assert msgs[2] == {"role": "assistant", "content": "There are 14205 orders."}


async def test_openai_model_sees_rejection_and_bad_json(fake_chat):
    fake_chat.script = [
        {"tool_calls": [tool_call(1, "run_sql", sql="DROP TABLE orders"),
                        {"id": "call_2", "type": "function",
                         "function": {"name": "run_sql", "arguments": "{not json"}}]},
        {"content": "I can only run read-only queries."},
    ]
    async with AnalystAgent(max_steps=5) as agent:
        a = await agent.ask("Delete all orders")
    results = {m["tool_call_id"]: m["content"] for m in tool_msgs(fake_chat.seen[1])}
    assert results["call_1"].startswith("ERROR:") and "Only SELECT" in results["call_1"]
    assert "not valid JSON" in results["call_2"]
    assert len(a.steps) == 1  # the unparseable call never reached the server


async def test_openai_step_cap(fake_chat):
    fake_chat.script = [{"tool_calls": [tool_call(i, "list_tables")]} for i in range(1, 10)]
    async with AnalystAgent(max_steps=3) as agent:
        a = await agent.ask("loop forever")
    assert len(a.steps) == 3 and a.text.startswith("(No final answer")


async def test_judge_completion_uses_the_judge_model(fake_chat, monkeypatch):
    monkeypatch.setenv("ANALYST_JUDGE_MODEL", "judge-model")
    fake_chat.script = [{"content": "CORRECT\nMatches."}]
    async with AnalystAgent() as agent:
        text = await agent.complete("grade this")
    assert text.startswith("CORRECT")
    assert fake_chat.seen[0]["model"] == "judge-model"


async def test_gemini_key_selects_gemini_and_survives_thought_signatures(fake_chat, monkeypatch):
    """GEMINI_API_KEY alone picks Gemini. Only the endpoint is redirected to the fake server.
    Gemini 3 returns a thought signature on tool calls and requires it echoed back."""
    monkeypatch.delenv("ANALYST_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeKey")
    signed = {**tool_call(1, "list_tables"), "extra_content": {"google": {"thought_signature": "SIG123"}}}
    fake_chat.script = [{"tool_calls": [signed]}, {"content": "Done."}]
    async with AnalystAgent(max_steps=5) as agent:
        assert (agent.provider, agent.model) == ("gemini", "gemini-3.5-flash-lite")
        a = await agent.ask("What tables exist?")
    assert a.text == "Done."
    assert fake_chat.auth[0] == "Bearer AIzaFakeKey"
    echoed = next(m for m in fake_chat.seen[1]["messages"] if m["role"] == "assistant")
    assert echoed["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "SIG123"}}


async def test_tools_without_arguments_declare_no_parameters(fake_chat):
    fake_chat.script = [{"content": "ok"}]
    async with AnalystAgent() as agent:
        await agent.ask("hi")
    fns = {t["function"]["name"]: t["function"] for t in fake_chat.seen[0]["tools"]}
    assert "parameters" not in fns["list_tables"]
    assert "parameters" in fns["run_sql"]


async def test_retired_default_model_falls_back_but_explicit_model_does_not(fake_chat, monkeypatch):
    monkeypatch.delenv("ANALYST_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.fake")
    fake_chat.script = [{"__status": 404}, {"__status": 404}, {"content": "hello"}]
    async with AnalystAgent() as agent:
        a = await agent.ask("hi")
        assert a.text == "hello"
        assert [r["model"] for r in fake_chat.seen] == [
            "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-flash-lite-latest"]
        assert agent.model == "gemini-flash-lite-latest" and a.model == "gemini-flash-lite-latest"

    # a model the user chose is never swapped silently
    import openai
    fake_chat.script, fake_chat.seen = [{"__status": 404}], []
    async with AnalystAgent(model="my-chosen-model") as agent:
        with pytest.raises(openai.NotFoundError):
            await agent.ask("hi")
    assert [r["model"] for r in fake_chat.seen] == ["my-chosen-model"]
