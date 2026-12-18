"""The analyst agent: a model + the MCP server's tools.

The agent is an MCP *client*. It spawns the analyst MCP server as a subprocess
(stdio) and hands the server's tools to a model backend (backends.py), which runs
the loop: call the model -> run the tools it asks for through MCP -> feed results
back -> repeat until it answers. Which model/provider is decided by providers.py.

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

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, get_default_environment, stdio_client

from .backends import Backend, Step, make_backend
from .providers import Resolved, resolve

MAX_STEPS = int(os.environ.get("ANALYST_MAX_STEPS", "15"))

# $ per million tokens (input, output). Used only for the cost estimate; models not
# listed here report cost as n/a.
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
- Write amounts as plain numbers with thousands separators and the currency name \
(for example "INR 337,311,677.70"). Do not use lakh, crore or "M"/"Cr" shorthand; \
you may add a rounded figure in brackets after the exact one.
- Keep it short; do not paste raw tables unless asked.
"""


@dataclass
class Answer:
    question: str
    text: str
    steps: list[Step] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    stop_reason: str | None = None
    model: str = ""

    @property
    def sql_calls(self) -> list[str]:
        return [s.input["sql"] for s in self.steps if s.tool == "run_sql" and "sql" in s.input]

    @property
    def cost_usd(self) -> float | None:
        price = PRICES_PER_MTOK.get(self.model)
        if price is None:
            return None
        return (self.input_tokens * price[0] + self.output_tokens * price[1]) / 1_000_000


def _server_env() -> dict[str, str]:
    """Environment for the MCP server subprocess: a safe base plus our own settings,
    and never an API key. The tool server has no business holding credentials."""
    env = get_default_environment()
    for k, v in os.environ.items():
        if k.startswith("ANALYST_") and "KEY" not in k:
            env[k] = v
    return env


class AnalystAgent:
    def __init__(self, provider: str | None = None, model: str | None = None,
                 max_steps: int = MAX_STEPS, on_step: Callable[[Step], None] | None = None):
        self.resolved: Resolved = resolve(provider, model)
        self.backend: Backend = make_backend(self.resolved)
        self.max_steps = max_steps
        self.on_step = on_step
        self.history: list[dict] = []   # prior turns as plain text only
        self._stack = AsyncExitStack()
        self._tool_names: list[str] = []

    @property
    def model(self) -> str:
        return self.backend.model  # may differ from the requested default after a fallback

    @property
    def provider(self) -> str:
        return self.resolved.name

    @property
    def tool_names(self) -> list[str]:
        return self._tool_names

    def reset(self) -> None:
        self.history.clear()

    async def __aenter__(self) -> "AnalystAgent":
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "analyst.mcp_server"], env=_server_env())
        read, write = await self._stack.enter_async_context(stdio_client(params))
        session = await self._stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        listed = await session.list_tools()
        self._tool_names = [t.name for t in listed.tools]
        await self.backend.setup(session, listed.tools)
        return self

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()

    async def list_models(self) -> list[str]:
        return await self.backend.list_models()

    async def complete(self, prompt: str) -> str:
        """One plain completion on the judge model (used by the eval)."""
        return await self.backend.complete(prompt)

    async def ask(self, question: str) -> Answer:
        messages = [*self.history, {"role": "user", "content": question}]
        started = time.perf_counter()
        out = await self.backend.run(SYSTEM_PROMPT, messages, self.max_steps, self.on_step)
        answer = Answer(question=question, text=out.text, steps=out.steps,
                        input_tokens=out.input_tokens, output_tokens=out.output_tokens,
                        seconds=time.perf_counter() - started, stop_reason=out.stop_reason,
                        model=self.model)
        if not answer.text:
            answer.text = (f"(No final answer: stopped after {len(answer.steps)} tool calls, "
                           f"stop_reason={answer.stop_reason}.)")
        self.history += [{"role": "user", "content": question},
                         {"role": "assistant", "content": answer.text}]
        return answer
