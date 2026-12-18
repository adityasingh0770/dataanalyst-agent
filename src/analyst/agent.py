"""The analyst agent: Claude + the MCP server's tools.

The agent is an MCP *client*. It spawns the analyst MCP server as a subprocess
(stdio), turns the server's tools into Claude tools with the SDK's MCP helper,
and lets the SDK's tool runner drive the loop (call Claude -> run the tools it
asks for through MCP -> feed results back -> repeat until it answers).

Use it as an async context manager, inside a single task:

    async with AnalystAgent() as agent:
        answer = await agent.ask("Which category grew the most in 2024?")
"""
from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field

from anthropic import AsyncAnthropic
from anthropic.lib.tools.mcp import async_mcp_tool
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

MODEL = os.environ.get("ANALYST_MODEL", "claude-opus-5-5")
MAX_STEPS = int(os.environ.get("ANALYST_MAX_STEPS", "15"))
# Server-side refusal fallback (beta). Set ANALYST_FALLBACKS=0 to turn it off.
USE_FALLBACKS = os.environ.get("ANALYST_FALLBACKS", "1") != "0"
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5",
                   "claude-fable-5-2", "claude-fable-5-1"}

# $ per million tokens (input, output), used only for the cost estimate.
PRICES_PER_MTOK = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

SYSTEM_PROMPT = """\
You are a careful data analyst for an online store. You answer questions by \
querying a read-only DuckDB database through your tools. Amounts are in INR.

How to work
- Start with list_tables, and use describe_table to get the exact spellings of \
categories, statuses and payment methods before you filter on them.
- Do the arithmetic in SQL, not in your head. Results show at most 100 rows, so \
aggregate.
- If a query fails, read the error, fix the query and retry.
- Sanity-check a surprising number with a second query before you rely on it. \
For "why" questions, break the metric down by the dimensions available \
(category, month, status, payment method, city) and report what the data \
shows. Say "consistent with" rather than claiming a cause the data cannot prove.
- If the question cannot be answered from these tables (for example profit \
margin, since there is no cost data), say so plainly instead of guessing.
- When a trend or comparison has more than three points, also call make_chart.

Business definitions (use them, and state any assumption you add)
- Revenue = SUM(order_items.quantity * order_items.unit_price) over orders \
whose status is not 'canceled'. Returned orders still count as revenue unless \
the question is about returns.
- Order value = the revenue of one order. Average order value = revenue / \
number of non-canceled orders.
- A quarter is a calendar quarter.

Answer format
- Lead with the direct answer and the key numbers, in plain language.
- Then one or two sentences on method or caveats. Mention a chart's file path if you made one.
- Keep it short; do not paste raw tables unless asked.
"""


@dataclass
class Step:
    tool: str
    input: dict


@dataclass
class Answer:
    question: str
    text: str
    steps: list[Step] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    stop_reason: str | None = None
    model: str = MODEL

    @property
    def sql_calls(self) -> list[str]:
        return [s.input["sql"] for s in self.steps if s.tool == "run_sql" and "sql" in s.input]

    @property
    def cost_usd(self) -> float | None:
        price = PRICES_PER_MTOK.get(self.model)
        if price is None:
            return None
        return (self.input_tokens * price[0] + self.output_tokens * price[1]) / 1_000_000


class AnalystAgent:
    def __init__(self, model: str = MODEL, max_steps: int = MAX_STEPS,
                 on_step: Callable[[Step], None] | None = None):
        self.model = model
        self.max_steps = max_steps
        self.on_step = on_step
        self.history: list[dict] = []   # prior turns as plain text only
        self._stack = AsyncExitStack()
        self._tools: list = []
        self._client: AsyncAnthropic | None = None

    def reset(self) -> None:
        self.history.clear()

    async def __aenter__(self) -> "AnalystAgent":
        self._client = AsyncAnthropic()  # credentials: `ant auth login` or ANTHROPIC_API_KEY
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "analyst.mcp_server"], env=dict(os.environ))
        read, write = await self._stack.enter_async_context(stdio_client(params))
        session = await self._stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        listed = await session.list_tools()
        self._tools = [async_mcp_tool(t, session) for t in listed.tools]
        return self

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()

    @property
    def client(self) -> AsyncAnthropic:
        assert self._client is not None, "use `async with AnalystAgent()`"
        return self._client

    @property
    def tool_names(self) -> list[str]:
        return [t.name for t in self._tools]

    async def ask(self, question: str) -> Answer:
        assert self._client is not None, "use `async with AnalystAgent()`"
        messages = [*self.history, {"role": "user", "content": question}]
        extra = {}
        if USE_FALLBACKS and self.model in FALLBACK_MODELS:
            extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

        answer = Answer(question=question, text="", model=self.model)
        started = time.perf_counter()
        runner = self._client.beta.messages.tool_runner(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=self._tools,
            messages=messages,
            max_iterations=self.max_steps,
            **extra,
        )
        final = None
        async for message in runner:
            final = message
            answer.input_tokens += message.usage.input_tokens or 0
            answer.output_tokens += message.usage.output_tokens or 0
            for block in message.content:
                if block.type == "tool_use":
                    step = Step(block.name, dict(block.input))
                    answer.steps.append(step)
                    if self.on_step:
                        self.on_step(step)
        answer.seconds = time.perf_counter() - started

        if final is not None:
            answer.stop_reason = final.stop_reason
            answer.text = "".join(b.text for b in final.content if b.type == "text").strip()
        if not answer.text:
            answer.text = (f"(No final answer: stopped after {len(answer.steps)} tool calls, "
                           f"stop_reason={answer.stop_reason}.)")

        self.history += [{"role": "user", "content": question},
                         {"role": "assistant", "content": answer.text}]
        return answer
