# Data Analyst Agent (Claude + MCP)

Ask questions about a database in plain English. A Claude agent explores the schema, writes SQL,
runs it read-only, fixes its own errors, draws charts, and explains the result.

The data tools live in an **MCP server**. The agent is an **MCP client**, and the same server also
works from Claude Desktop and Claude Code.

```
                    stdio (MCP)
 ┌───────────────┐ ◄──────────────► ┌───────────────────────────────┐
 │ analyst agent │                  │ analyst MCP server            │
 │ (Claude API + │                  │  list_tables  describe_table  │
 │  tool runner) │                  │  run_sql      make_chart      │──► DuckDB (read-only)
 └───────────────┘                  │  schema://overview (resource) │
        ▲                           └───────────────────────────────┘
   CLI / eval harness                 ▲
                                      └── also usable from Claude Desktop / Claude Code
```

## Quick start

```powershell
cd data-analyst-agent
python -m venv .venv                  # skip if .venv already exists
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m analyst.data                # builds data\shop.duckdb (--force to rebuild)

ant auth login                        # or: copy .env.example to .env and set ANTHROPIC_API_KEY
analyst "Which category had the biggest revenue drop in Q4 2024, and why?"
analyst                               # interactive; remembers earlier questions
```

Offline checks (no API key, no cost): `pytest` (builds the database automatically on a fresh clone).

## Safety design

SQL written by a model is untrusted input. Two independent layers, both in code (never the prompt):

1. `sqlglot` parses every query. It must be **one SELECT**, and filesystem or env functions
   (`read_csv`, `glob`, `getenv`, ...) and file-path tables are rejected (`src/analyst/sqlguard.py`).
2. The DuckDB connection is **read-only** with `enable_external_access=false` and
   `lock_configuration=true`, so even a query that slips past layer 1 cannot write or read files.
   `tests/test_tools.py` attacks this layer directly.

Also: 10 s query timeout, 100 rows returned per query, table names allow-listed in `describe_table`,
and charts are built server-side from a spec (`chart_type`, `x`, `y`). The model never supplies code to execute.

## Data

Synthetic and deterministic (seed 42): customers, products, orders, order_items, reviews (~14k orders,
2023-2024, INR). It plants known patterns so questions have verifiable answers: Fashion collapses from
Oct 2024, Electronics peaks Nov-Dec, Fashion has a high return rate, Home & Garden has lower ratings.

## Evaluation

`src/analyst/evals/questions.py` holds 24 questions in 3 tiers (lookup, join/aggregate, multi-step),
each with a gold SQL query. The gold SQL is executed to get ground truth, and SQL text is never compared.

- **accuracy (headline):** a small judge model (`claude-haiku-5-5`) checks the agent's *final answer text*
  against the gold result. This matches what a user experiences, and it does not penalise an agent that runs the full
  ranking and names the winner, or runs a sanity-check query last.
- **data_found:** some query the agent ran returned exactly the gold result set (strict, order-insensitive,
  floats at 2 decimals, extra columns allowed). It shows whether the agent found the right data.
- `--no-judge` skips the judge calls and scores only the strict last-query match.

```powershell
python -m analyst.evals.run --limit 3        # try 3 first; this spends real API credits
python -m analyst.evals.run                  # all 24
python -m analyst.evals.run --model claude-sonnet-5-5   # compare models
```

Results (accuracy by tier, average steps, latency, cost per question) are written to `evals/results/`.
Record your numbers here once you have them:

| Run | Model | Accuracy | data_found | T1 | T2 | T3 | Avg steps | Avg cost |
|---|---|---|---|---|---|---|---|---|
| baseline | | | | | | | | |

## Use the MCP server from Claude Desktop / Claude Code

Claude Code:

```powershell
claude mcp add data-analyst -- "C:\Users\aditya singh\Desktop\data-analyst-agent\.venv\Scripts\python.exe" -m analyst.mcp_server
```

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "data-analyst": {
      "command": "C:\\Users\\aditya singh\\Desktop\\data-analyst-agent\\.venv\\Scripts\\python.exe",
      "args": ["-m", "analyst.mcp_server"]
    }
  }
}
```

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `ANALYST_MODEL` | `claude-opus-5-5` | model for the agent and the eval |
| `ANALYST_MAX_STEPS` | `15` | max model turns per question |
| `ANALYST_FALLBACKS` | `1` | `0` disables the server-side refusal fallback beta |
| `ANALYST_DB` | `data/shop.duckdb` | point the server at another DuckDB file |

## Layout

```
src/analyst/
  data.py        synthetic dataset -> DuckDB
  sqlguard.py    layer 1: static SQL validation
  tools.py       tool logic (layer 2: read-only connection), no MCP dependency
  mcp_server.py  MCP server wrapping tools.py
  agent.py       MCP client + Claude tool-runner loop
  cli.py         `analyst` command
  evals/         questions, scoring, runner
tests/           guard, tools, MCP over stdio, agent wiring, eval gold SQL
```

## Ideas to extend

- Retrieve only the relevant tables for large schemas instead of listing everything.
- Add a "cannot answer" tier to the eval (e.g. profit margin has no cost data).
- Add a Postgres or filesystem MCP server so the agent can analyse a user's own data.
- Add a Streamlit front end that shows the tool-call trace and renders charts.
