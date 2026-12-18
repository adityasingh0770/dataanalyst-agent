"""Run the eval set against the agent and report accuracy.

    python -m analyst.evals.run --limit 3        # try this first
    python -m analyst.evals.run                  # all questions
    python -m analyst.evals.run --tier 3 --provider openai --model gpt-4.1
    python -m analyst.evals.run --no-judge       # strict SQL-result match only (no judge calls)

This calls the Claude API for every question and costs real money; read the
cost line from a --limit 3 run before running the full set.

Metrics
  accuracy (headline)  a judge model compares the agent's FINAL ANSWER TEXT with the
                       result of the gold SQL. This is what a user would experience,
                       and it is robust to an agent that runs the full ranking and
                       names the winner, or runs a sanity-check query last.
  data_found           some SQL the agent ran returned exactly the gold result set
                       (strict, order-insensitive). Shows whether it found the right data.
  last_call_match      the agent's last executable SQL matched gold exactly.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path

import anthropic
import openai
from dotenv import load_dotenv

from .. import agent as agent_mod
from ..agent import AnalystAgent
from ..config import ROOT
from ..console import make_console_safe
from ..providers import ProviderError
from ..tools import QueryResult, ToolError, run_query, to_markdown
from .questions import QUESTIONS
from .scoring import results_match

JUDGE_PROMPT = """\
You are grading a data analyst's answer against ground truth.

Question: {question}

Ground-truth result (from a trusted SQL query):
{gold}

Analyst's answer:
{answer}

Is the analyst's answer correct? It must state every entity and number the question \
asks for. Accept formatting differences (digit grouping, currency symbols, "14,205" vs \
14205, 7.6% vs 7.57%) and extra correct detail. Numbers must agree with the ground truth \
at the precision the analyst states: if it gives two decimals they must equal the ground \
truth rounded to two decimals, while a coarser summary such as "about 2.0 million" or \
"~5.05 Cr" is fine when it rounds correctly. Reject any other numeric difference, the \
wrong entity, a missing part of the question, or a refusal to answer.

Work through it carefully before you decide. Convert units yourself (1 lakh = 100,000; \
1 crore = 10,000,000; 1 million = 1,000,000) and compare every number one by one \
against the ground truth; do not trust a sentence that says the numbers match.

Reply with CORRECT or INCORRECT on the first line, then one short sentence of reasoning."""


TRANSIENT = (anthropic.RateLimitError, anthropic.APITimeoutError, anthropic.APIConnectionError,
             openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError)


async def ask_with_retry(agent: AnalystAgent, question: str, attempts: int = 3, cooldown: float = 45.0):
    """Rate limits and timeouts are the provider's problem, not a wrong answer: wait and retry."""
    for i in range(attempts):
        try:
            return await agent.ask(question)
        except TRANSIENT as e:
            if i == attempts - 1:
                raise
            print(f"   {type(e).__name__}; waiting {cooldown * (i + 1):.0f}s then retrying", flush=True)
            await asyncio.sleep(cooldown * (i + 1))


def run_data_checks(question: dict, sql_calls: list[str]) -> dict:
    """Execute the agent's SQL and compare each result set with gold."""
    gold = run_query(question["gold"], max_rows=100_000)
    executed: list[QueryResult] = []
    for sql in sql_calls:
        try:
            executed.append(run_query(sql, max_rows=100_000))
        except ToolError:
            continue
    return {
        "gold_table": to_markdown(run_query(question["gold"], max_rows=20)),
        "last_call_match": bool(executed) and results_match(gold, executed[-1]),
        "data_found": any(results_match(gold, r) for r in executed),
    }


async def judge(agent: AnalystAgent, question: str, gold_table: str, answer: str,
                attempts: int = 3, cooldown: float = 45.0) -> tuple[bool, str]:
    """Grade one answer. Rate limits and timeouts are retried; if the judge is still unavailable the
    exception propagates, so the row is reported as an error instead of being silently scored wrong."""
    for i in range(attempts):
        try:
            text = await agent.complete(JUDGE_PROMPT.format(question=question, gold=gold_table, answer=answer))
            break
        except TRANSIENT as e:
            if i == attempts - 1:
                raise
            print(f"   judge {type(e).__name__}; waiting {cooldown * (i + 1):.0f}s then retrying", flush=True)
            await asyncio.sleep(cooldown * (i + 1))
    first = text.split("\n", 1)[0].strip().upper()
    return first.startswith("CORRECT"), text.replace("\n", " ")[:300]


async def run(selected: list[dict], provider: str | None, model: str | None,
              use_judge: bool) -> tuple[list[dict], AnalystAgent]:
    rows = []
    async with AnalystAgent(provider=provider, model=model, max_steps=agent_mod.MAX_STEPS) as agent:
        for q in selected:
            agent.reset()  # every question starts from a clean context
            try:
                ans = await ask_with_retry(agent, q["question"])
                checks = run_data_checks(q, ans.sql_calls)
                if use_judge:
                    correct, reason = await judge(agent, q["question"], checks["gold_table"], ans.text)
                else:
                    correct, reason = checks["last_call_match"], "strict last-call match"
                row = dict(id=q["id"], tier=q["tier"], question=q["question"], answer=ans.text,
                           correct=correct, reason=reason, steps=len(ans.steps), sql_calls=ans.sql_calls,
                           seconds=round(ans.seconds, 1), input_tokens=ans.input_tokens,
                           output_tokens=ans.output_tokens, cost_usd=ans.cost_usd,
                           data_found=checks["data_found"], last_call_match=checks["last_call_match"],
                           error=False)
            except Exception as e:  # keep going; record the failure
                row = dict(id=q["id"], tier=q["tier"], question=q["question"], correct=False,
                           reason=f"{type(e).__name__}: {e}", steps=0, seconds=0.0, cost_usd=None,
                           data_found=False, last_call_match=False, error=True)
            rows.append(row)
            cost = f"${row['cost_usd']:.3f}" if row.get("cost_usd") is not None else "n/a"
            print(f"{'PASS' if row['correct'] else 'FAIL'} {row['id']} (tier {row['tier']}) "
                  f"steps={row['steps']} {row['seconds']}s {cost} data_found={row['data_found']}  "
                  f"{row['reason'][:90]}", flush=True)
    return rows, agent


def summarize(rows: list[dict], agent: AnalystAgent) -> dict:
    n = len(rows) or 1
    costs = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
    by_tier = {}
    for t in sorted({r["tier"] for r in rows}):
        tr = [r for r in rows if r["tier"] == t]
        by_tier[t] = f"{sum(r['correct'] for r in tr)}/{len(tr)}"
    return {
        "provider": agent.provider, "model": agent.model, "questions": len(rows),
        "accuracy": round(sum(r["correct"] for r in rows) / n, 3),
        "errors": sum(r["error"] for r in rows),   # provider failures, counted as wrong in accuracy
        "accuracy_excluding_errors": round(
            sum(r["correct"] for r in rows) / max(1, sum(not r["error"] for r in rows)), 3),
        "data_found_rate": round(sum(r["data_found"] for r in rows) / n, 3),
        "last_call_match_rate": round(sum(r["last_call_match"] for r in rows) / n, 3),
        "by_tier": by_tier,
        "avg_steps": round(sum(r["steps"] for r in rows) / n, 1),
        "avg_seconds": round(sum(r["seconds"] for r in rows) / n, 1),
        "avg_agent_cost_usd": round(sum(costs) / len(costs), 4) if costs else None,
        "judge_model": agent.backend.judge_model,
    }


async def rejudge(path: str, provider: str | None, judge_model: str | None) -> None:
    """Re-grade the saved answers of an earlier run with (possibly) a different judge.
    No agent calls are made, so it is quick and cheap; use it to calibrate the judge."""
    from types import SimpleNamespace

    from ..backends import make_backend
    from ..providers import resolve

    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    resolved = resolve(provider or saved["summary"]["provider"], saved["summary"]["model"])
    if judge_model:
        resolved = type(resolved)(resolved.spec, resolved.api_key, resolved.base_url, resolved.model,
                                  judge_model, True)
    backend = make_backend(resolved)
    questions = {q["id"]: q for q in QUESTIONS}
    changed = unavailable = 0
    for row in saved["rows"]:
        if row.get("error") or not row.get("answer"):
            continue
        q = questions[row["id"]]
        gold_table = to_markdown(run_query(q["gold"], max_rows=20))
        try:
            correct, reason = await judge(backend, q["question"], gold_table, row["answer"])
        except Exception as e:  # keep the earlier verdict rather than overwrite it with an outage
            unavailable += 1
            print(f"KEEP {row['id']}  judge unavailable ({type(e).__name__}); previous verdict kept", flush=True)
            continue
        flag = "" if correct == row["correct"] else "   <-- changed"
        changed += bool(flag)
        print(f"{'PASS' if correct else 'FAIL'} {row['id']}{flag}  {reason[:110]}", flush=True)
        row["correct"], row["reason"] = correct, reason
    shim = SimpleNamespace(provider=resolved.name, model=resolved.model, backend=backend)
    summary = summarize(saved["rows"], shim)
    print(f"\n{changed} verdicts changed, {unavailable} kept because the judge was unavailable.\n" + json.dumps(summary, indent=2))
    out = Path(path).with_name(Path(path).stem + f"-rejudged-{re.sub(r'[^A-Za-z0-9._-]+', '_', backend.judge_model)}.json")
    out.write_text(json.dumps({"summary": summary, "rows": saved["rows"]}, indent=2, default=str), encoding="utf-8")
    print(f"Details: {out}")


def main() -> None:
    load_dotenv()
    make_console_safe()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", type=int, choices=[1, 2, 3])
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--provider", help="anthropic, openai, gemini, groq, openrouter, ollama, custom "
                                       "(default: detected from your API key)")
    ap.add_argument("--model", help="model name (default: the provider's default, or ANALYST_MODEL)")
    ap.add_argument("--no-judge", action="store_true", help="skip the judge; use strict last-call match")
    ap.add_argument("--rejudge", metavar="RESULTS.json",
                    help="re-grade a saved run with --judge-model, without calling the agent again")
    ap.add_argument("--judge-model", help="judge model for --rejudge (default: ANALYST_JUDGE_MODEL or the run's model)")
    args = ap.parse_args()
    if args.rejudge:
        try:
            asyncio.run(rejudge(args.rejudge, args.provider, args.judge_model))
        except ProviderError as e:
            raise SystemExit(str(e))
        return

    selected = [q for q in QUESTIONS
                if (args.tier is None or q["tier"] == args.tier)
                and (not args.ids or q["id"] in args.ids)]
    if args.limit:
        selected = selected[: args.limit]

    try:
        rows, agent = asyncio.run(run(selected, args.provider, args.model, use_judge=not args.no_judge))
    except ProviderError as e:
        raise SystemExit(str(e))
    summary = summarize(rows, agent)
    out_dir = ROOT / "evals" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", agent.model)
    out = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{agent.provider}-{safe_model}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, default=str), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2))
    print(f"Details: {out}")


if __name__ == "__main__":
    main()
