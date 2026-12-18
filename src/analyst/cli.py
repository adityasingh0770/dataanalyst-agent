"""Command line interface.

    analyst                      interactive session (remembers earlier questions)
    analyst "your question"      one-shot
    analyst --provider openai --model gpt-4.1 "your question"
"""
from __future__ import annotations

import argparse
import asyncio
import sys

import anthropic
import openai
from dotenv import load_dotenv

from .agent import Answer, AnalystAgent, Step
from .console import make_console_safe
from .providers import ProviderError, missing_credentials_message


def _show_step(step: Step) -> None:
    detail = step.input.get("sql") or step.input.get("table") or step.input.get("title") or ""
    detail = " ".join(str(detail).split())
    print(f"  -> {step.tool}: {detail[:110]}{'...' if len(detail) > 110 else ''}", flush=True)


def _show_answer(a: Answer) -> None:
    print(f"\n{a.text}\n")
    cost = f", ~${a.cost_usd:.3f}" if a.cost_usd is not None else ""
    print(f"[{len(a.steps)} tool calls, {a.input_tokens}/{a.output_tokens} tokens in/out, "
          f"{a.seconds:.1f}s{cost}]\n")


async def _run(question: str | None, provider: str | None, model: str | None,
               list_models: bool = False) -> None:
    async with AnalystAgent(provider=provider, model=model, on_step=_show_step) as agent:
        if list_models:
            print(f"Models reported by {agent.provider} (a listed model can still be retired):")
            print("\n".join(await agent.list_models()))
            return
        if question:
            _show_answer(await agent.ask(question))
            return
        print(f"Data analyst agent: {agent.provider} / {agent.model}. "
              f"Tools: {', '.join(agent.tool_names)}")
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
    make_console_safe()
    ap = argparse.ArgumentParser(description="Ask questions about the shop database.")
    ap.add_argument("question", nargs="?", help="omit for an interactive session")
    ap.add_argument("--provider", help="anthropic, openai, gemini, groq, openrouter, ollama, custom "
                                       "(default: detected from your API key)")
    ap.add_argument("--model", help="model name (default: the provider's default, or ANALYST_MODEL)")
    ap.add_argument("--list-models", action="store_true", help="print the models your key can see and exit")
    args = ap.parse_args()
    try:
        asyncio.run(_run(args.question, args.provider, args.model, args.list_models))
    except ProviderError as e:
        sys.exit(str(e))
    except (anthropic.AuthenticationError, openai.AuthenticationError):
        sys.exit("The provider rejected the API key.\n" + missing_credentials_message())
    except TypeError as e:  # the Anthropic SDK raises this when it finds no credential at all
        if "authentication method" in str(e):
            sys.exit(missing_credentials_message())
        raise
    except (anthropic.RateLimitError, openai.RateLimitError):
        sys.exit("Rate limit or quota reached (free tiers are small). Wait a minute and retry, "
                 "check your plan's quota, or pick a different model with --model.")
    except (anthropic.NotFoundError, openai.NotFoundError) as e:
        sys.exit(f"The provider does not know that model or endpoint ({e}). "
                 "Set ANALYST_MODEL (or pass --model) to a model your key can use.")


if __name__ == "__main__":
    main()
