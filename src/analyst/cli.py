"""Command line interface.

    analyst                      interactive session (remembers earlier questions)
    analyst "your question"      one-shot
"""
from __future__ import annotations

import argparse
import asyncio
import sys

import anthropic
from dotenv import load_dotenv

from . import agent as agent_mod
from .agent import Answer, AnalystAgent, Step


def _show_step(step: Step) -> None:
    detail = step.input.get("sql") or step.input.get("table") or step.input.get("title") or ""
    detail = " ".join(str(detail).split())
    print(f"  -> {step.tool}: {detail[:110]}{'...' if len(detail) > 110 else ''}", flush=True)


def _show_answer(a: Answer) -> None:
    print(f"\n{a.text}\n")
    cost = f", ~${a.cost_usd:.3f}" if a.cost_usd is not None else ""
    print(f"[{len(a.steps)} tool calls, {a.input_tokens}/{a.output_tokens} tokens in/out, "
          f"{a.seconds:.1f}s{cost}]\n")


async def _run(question: str | None, model: str) -> None:
    async with AnalystAgent(model=model, on_step=_show_step) as agent:
        if question:
            _show_answer(await agent.ask(question))
            return
        print(f"Data analyst agent ({model}). Tools: {', '.join(agent.tool_names)}")
        print("Ask a question, 'new' to forget context, 'quit' to exit.\n")
        while True:
            try:
                q = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if q in ("quit", "exit"):
                return
            if q == "new":
                agent.reset()
                print("(context cleared)")
            elif q:
                _show_answer(await agent.ask(q))


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Ask questions about the shop database.")
    ap.add_argument("question", nargs="?", help="omit for an interactive session")
    ap.add_argument("--model", default=agent_mod.MODEL)
    args = ap.parse_args()
    no_creds = ("No valid credentials. Run `ant auth login`, or set ANTHROPIC_API_KEY "
                "(see .env.example).")
    try:
        asyncio.run(_run(args.question, args.model))
    except anthropic.AuthenticationError:
        sys.exit(no_creds)
    except TypeError as e:  # the SDK raises this when no credential can be found at all
        if "authentication method" in str(e):
            sys.exit(no_creds)
        raise


if __name__ == "__main__":
    main()
