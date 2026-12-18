"""Run the eval set against the agent and report accuracy.

    python -m analyst.evals.run --limit 3        # try this first
    python -m analyst.evals.run                  # all questions
    python -m analyst.evals.run --tier 3 --model claude-sonnet-5-5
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
import os
import time

import anthropic
from dotenv import load_dotenv

from .. import agent as agent_mod
from ..agent import AnalystAgent
from ..config import ROOT
from ..tools import QueryResult, ToolError, run_query, to_markdown
from .questions import QUESTIONS
from .scoring import results_match

JUDGE_MODEL = os.environ.get("ANALYST_JUDGE_MODEL", "claude-haiku-5-5")

JUDGE_PROMPT = """\
You are grading a data analyst's answer against ground truth.

Question: {question}

Ground-truth result (from a trusted SQL query):
{gold}

Analyst's answer:
{answer}

Is the analyst's answer correct? It must state every entity and number the question \
asks for, consistent with the ground truth. Accept rounding and formatting differences \
(for example "about 2.0 million" for 2,000,217, or 7.6% for 7.57) and extra correct \
detail; reject wrong numbers, the wrong entity, a missing part of the question, or a \
refusal to answer.

Reply with CORRECT or INCORRECT on the first line, then one short sentence of reasoning."""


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


async def judge(client: anthropic.AsyncAnthropic, question: str, gold_table: str, answer: str) -> tuple[bool, str]:
    try:
        msg = await client.messages.create(
            model=JUDGE_MODEL,
            max_tokens=1000,
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                question=question, gold=gold_table, answer=answer)}],
        )
    except anthropic.APIError as e:
        return False, f"judge error: {type(e).__name__}"
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    first = text.split("\n", 1)[0].strip().upper()
    return first.startswith("CORRECT"), text.replace("\n", " ")[:300]


async def run(selected: list[dict], model: str, use_judge: bool) -> list[dict]:
    rows = []
    async with AnalystAgent(model=model, max_steps=agent_mod.MAX_STEPS) as agent:
        for q in selected:
            agent.reset()  # every question starts from a clean context
            try:
                ans = await agent.ask(q["question"])
                checks = run_data_checks(q, ans.sql_calls)
                if use_judge:
                    correct, reason = await judge(agent.client, q["question"], checks["gold_table"], ans.text)
                else:
                    correct, reason = checks["last_call_match"], "strict last-call match"
                row = dict(id=q["id"], tier=q["tier"], question=q["question"], answer=ans.text,
                           correct=correct, reason=reason, steps=len(ans.steps), sql_calls=ans.sql_calls,
                           seconds=round(ans.seconds, 1), input_tokens=ans.input_tokens,
                           output_tokens=ans.output_tokens, cost_usd=ans.cost_usd,
                           data_found=checks["data_found"], last_call_match=checks["last_call_match"])
            except Exception as e:  # keep going; record the failure
                row = dict(id=q["id"], tier=q["tier"], question=q["question"], correct=False,
                           reason=f"{type(e).__name__}: {e}", steps=0, seconds=0.0, cost_usd=None,
                           data_found=False, last_call_match=False)
            rows.append(row)
            cost = f"${row['cost_usd']:.3f}" if row.get("cost_usd") is not None else "n/a"
            print(f"{'PASS' if row['correct'] else 'FAIL'} {row['id']} (tier {row['tier']}) "
                  f"steps={row['steps']} {row['seconds']}s {cost} data_found={row['data_found']}  "
                  f"{row['reason'][:90]}", flush=True)
    return rows


def summarize(rows: list[dict], model: str) -> dict:
    n = len(rows) or 1
    costs = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
    by_tier = {}
    for t in sorted({r["tier"] for r in rows}):
        tr = [r for r in rows if r["tier"] == t]
        by_tier[t] = f"{sum(r['correct'] for r in tr)}/{len(tr)}"
    return {
        "model": model, "questions": len(rows),
        "accuracy": round(sum(r["correct"] for r in rows) / n, 3),
        "data_found_rate": round(sum(r["data_found"] for r in rows) / n, 3),
        "last_call_match_rate": round(sum(r["last_call_match"] for r in rows) / n, 3),
        "by_tier": by_tier,
        "avg_steps": round(sum(r["steps"] for r in rows) / n, 1),
        "avg_seconds": round(sum(r["seconds"] for r in rows) / n, 1),
        "avg_agent_cost_usd": round(sum(costs) / len(costs), 4) if costs else None,
        "judge_model": JUDGE_MODEL,
    }


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", type=int, choices=[1, 2, 3])
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model", default=agent_mod.MODEL)
    ap.add_argument("--no-judge", action="store_true", help="skip the judge; use strict last-call match")
    args = ap.parse_args()

    selected = [q for q in QUESTIONS
                if (args.tier is None or q["tier"] == args.tier)
                and (not args.ids or q["id"] in args.ids)]
    if args.limit:
        selected = selected[: args.limit]

    rows = asyncio.run(run(selected, args.model, use_judge=not args.no_judge))
    summary = summarize(rows, args.model)
    out_dir = ROOT / "evals" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{args.model}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, default=str), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2))
    print(f"Details: {out}")


if __name__ == "__main__":
    main()
