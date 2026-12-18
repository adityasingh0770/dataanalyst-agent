"""Model backends: one agent loop per wire protocol.

Both backends do the same job - send the conversation and the MCP server's tools
to a model, execute the tool calls it asks for through the MCP session, feed the
results back, and stop when the model answers. Everything above this module
(agent, CLI, eval) is provider-agnostic; the MCP server is untouched.
"""
from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

from anthropic import AsyncAnthropic
from anthropic.lib.tools.mcp import async_mcp_tool
from mcp import ClientSession, MCPError
import openai
from openai import AsyncOpenAI

from .providers import Resolved

# Server-side refusal fallback (Anthropic beta). Set ANALYST_FALLBACKS=0 to turn it off.
USE_FALLBACKS = os.environ.get("ANALYST_FALLBACKS", "1") != "0"
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5",
                   "claude-fable-5-2", "claude-fable-5-1"}


@dataclass
class Step:
    tool: str
    input: dict


@dataclass
class Outcome:
    text: str = ""
    steps: list[Step] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str | None = None


class Backend(ABC):
    def __init__(self, resolved: Resolved):
        self.resolved = resolved
        self.model = resolved.model

    @abstractmethod
    async def setup(self, session: ClientSession, mcp_tools: list) -> None: ...

    @abstractmethod
    async def run(self, system: str, messages: list[dict], max_steps: int,
                  on_step: Callable[[Step], None] | None) -> Outcome: ...

    @abstractmethod
    async def complete(self, prompt: str) -> str:
        """One plain completion on the judge model (used by the eval)."""

    @property
    def judge_model(self) -> str:
        return self.resolved.judge_model or self.model

    @abstractmethod
    async def list_models(self) -> list[str]: ...


# ---------------------------------------------------------------- Anthropic

class AnthropicBackend(Backend):
    def __init__(self, resolved: Resolved):
        super().__init__(resolved)
        # With no key, the SDK looks for an `ant auth login` credential by itself.
        self.client = AsyncAnthropic(api_key=resolved.api_key) if resolved.api_key else AsyncAnthropic()
        self.tools: list = []

    async def setup(self, session, mcp_tools):
        self.tools = [async_mcp_tool(t, session) for t in mcp_tools]

    async def run(self, system, messages, max_steps, on_step):
        extra: dict[str, Any] = {}
        if USE_FALLBACKS and self.model in FALLBACK_MODELS:
            extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        runner = self.client.beta.messages.tool_runner(
            model=self.model, max_tokens=16000, system=system, tools=self.tools,
            messages=messages, max_iterations=max_steps, **extra)
        out, final = Outcome(), None
        async for message in runner:
            final = message
            out.input_tokens += message.usage.input_tokens or 0
            out.output_tokens += message.usage.output_tokens or 0
            for block in message.content:
                if block.type == "tool_use":
                    step = Step(block.name, dict(block.input))
                    out.steps.append(step)
                    if on_step:
                        on_step(step)
        if final is not None:
            out.stop_reason = final.stop_reason
            out.text = "".join(b.text for b in final.content if b.type == "text").strip()
        return out

    async def complete(self, prompt):
        msg = await self.client.messages.create(
            model=self.judge_model, max_tokens=1000,
            messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in msg.content if b.type == "text").strip()

    async def list_models(self):
        return sorted([m.id async for m in self.client.models.list()])


# ----------------------------------------------- OpenAI-compatible protocol

def simplify_schema(node: Any) -> Any:
    """Make an MCP/pydantic JSON schema acceptable to stricter OpenAI-compatible servers.

    Drops 'title' annotations (but not a property that happens to be named title),
    '$schema' and boolean 'additionalProperties', and collapses Optional[X], which
    pydantic emits as anyOf [X, null], into X.
    """
    if isinstance(node, list):
        return [simplify_schema(n) for n in node]
    if not isinstance(node, dict):
        return node
    node = {k: simplify_schema(v) for k, v in node.items()
            if not (k == "title" and isinstance(v, str))
            and not (k == "$schema" and isinstance(v, str))
            and not (k == "additionalProperties" and isinstance(v, bool))}
    for key in ("anyOf", "oneOf"):
        options = node.get(key)
        if isinstance(options, list) and len(options) == 2:
            non_null = [o for o in options if o.get("type") != "null"]
            if len(non_null) == 1:
                node = {**{k: v for k, v in node.items() if k != key}, **non_null[0]}
                if node.get("default", 0) is None:
                    node.pop("default")
    return node


class OpenAICompatBackend(Backend):
    def __init__(self, resolved: Resolved):
        super().__init__(resolved)
        # Free tiers (Gemini, Groq, ...) rate-limit hard; the SDK backs off and honours Retry-After.
        # The timeout is short because some models stall; the SDK default is 10 minutes.
        self.client = AsyncOpenAI(api_key=resolved.api_key, base_url=resolved.base_url, max_retries=4,
                                  timeout=float(os.environ.get("ANALYST_TIMEOUT_S", "90")))
        # Only a model the user did NOT choose may be swapped for a working alternative.
        self._fallbacks = [] if resolved.model_explicit else list(resolved.spec.fallback_models)
        self.session: ClientSession | None = None
        self.tools: list[dict] = []

    async def setup(self, session, mcp_tools):
        self.session = session
        self.tools = []
        for t in mcp_tools:
            fn: dict[str, Any] = {"name": t.name, "description": t.description or ""}
            params = simplify_schema(getattr(t, "input_schema", None) or t.inputSchema)
            if params.get("properties"):  # a tool with no arguments declares no parameters at all
                fn["parameters"] = params
            self.tools.append({"type": "function", "function": fn})

    async def _chat(self, model: str | None = None, **kwargs):
        """chat.completions.create, retrying the default model's fallbacks on 404
        (providers retire models while still listing them)."""
        while True:
            used = model or self.model
            try:
                return await self.client.chat.completions.create(model=used, **kwargs)
            except openai.NotFoundError:
                if used != self.model or not self._fallbacks:
                    raise
                self.model = self._fallbacks.pop(0)

    async def _call_tool(self, name: str, args: dict) -> str:
        assert self.session is not None
        try:
            res = await self.session.call_tool(name, arguments=args)
        except MCPError as e:  # e.g. unknown tool or arguments the server rejected
            return f"ERROR: {e}"
        text = "".join(getattr(c, "text", "") for c in res.content)
        return f"ERROR: {text}" if res.is_error else text

    async def run(self, system, messages, max_steps, on_step):
        conv: list[dict] = [{"role": "system", "content": system}, *messages]
        out = Outcome()
        for _ in range(max_steps):
            resp = await self._chat(messages=conv, tools=self.tools)
            if resp.usage:
                out.input_tokens += resp.usage.prompt_tokens or 0
                out.output_tokens += resp.usage.completion_tokens or 0
            choice = resp.choices[0]
            msg = choice.message
            out.stop_reason = choice.finish_reason
            calls = msg.tool_calls or []
            if not calls:
                out.text = (msg.content or "").strip()
                return out
            # Echo the calls back exactly as received, including provider extras: Gemini 3
            # models return a thought signature (extra_content) that must come back with them.
            conv.append({
                "role": "assistant", "content": msg.content,
                "tool_calls": [c.model_dump(exclude_none=True) for c in calls],
            })
            for c in calls:
                try:
                    args = json.loads(c.function.arguments or "{}")
                except json.JSONDecodeError:
                    result = "ERROR: the tool arguments were not valid JSON; call the tool again."
                else:
                    step = Step(c.function.name, args)
                    out.steps.append(step)
                    if on_step:
                        on_step(step)
                    result = await self._call_tool(c.function.name, args)
                conv.append({"role": "tool", "tool_call_id": c.id, "content": result})
        return out  # step cap reached without a final answer

    async def complete(self, prompt):
        resp = await self._chat(model=self.judge_model, messages=[{"role": "user", "content": prompt}])
        return (resp.choices[0].message.content or "").strip()

    async def list_models(self):
        return sorted([m.id async for m in self.client.models.list()])


def make_backend(resolved: Resolved) -> Backend:
    return AnthropicBackend(resolved) if resolved.spec.protocol == "anthropic" else OpenAICompatBackend(resolved)
