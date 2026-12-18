# Data Analyst Agent (MCP, any model)

Ask questions about a database in plain English. An LLM agent explores the schema, writes SQL,
runs it read-only, fixes its own errors, draws charts, and explains the result.

The data tools live in an **MCP server**. The agent is an **MCP client**, and the same server also
works from Claude Desktop and Claude Code. The agent works with **Claude, OpenAI, Gemini, Groq,
OpenRouter, local Ollama models, or any OpenAI-compatible server**; the key you set picks the provider.

```
                    stdio (MCP)
 ┌───────────────┐ ◄──────────────► ┌───────────────────────────────┐
 │ analyst agent │                  │ analyst MCP server            │
 │ (any LLM via  │                  │  list_tables  describe_table  │
 │  backends.py) │                  │  run_sql      make_chart      │──► DuckDB (read-only)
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

Copy-Item .env.example .env           # then put ONE key in .env (see Providers below)
analyst "Which category had the biggest revenue drop in Q4 2024, and why?"
analyst                               # interactive; remembers earlier questions
```

Offline checks (no API key, no cost): `pytest` (builds the database automatically on a fresh clone).

## Providers and keys

Set one key in `.env` (or your shell) and the provider is detected. No flags needed.

| Key | Provider | Default model |
|---|---|---|
| `ANTHROPIC_API_KEY` (or `ant auth login`) | Claude | `claude-opus-5-5` |
| `OPENAI_API_KEY` | OpenAI | `gpt-4.1` |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | Google Gemini | `gemini-3.5-flash-lite` |
| `GROQ_API_KEY` | Groq | `llama-3.3-70b-versatile` |
| `OPENROUTER_API_KEY` | OpenRouter | `openai/gpt-4.1` |
| `ANALYST_API_KEY` | any of the above, recognised by prefix (`sk-ant-`, `sk-or-`, `gsk_`, `AIza`, `AQ.`, `sk-`) | |
| none, `ANALYST_PROVIDER=ollama` | local Ollama | `llama3.1` |
| `ANALYST_BASE_URL` + `ANALYST_MODEL` | any OpenAI-compatible server (vLLM, LM Studio, Together, ...) | |

Override with `--provider`, `--model`, `ANALYST_PROVIDER` or `ANALYST_MODEL`. If a default model name is
retired or your key can't use it, pass `--model` with one it can. Two protocols do all the work:
the Anthropic Messages API, and the OpenAI Chat Completions protocol that most other providers speak.
If several keys are set, the order is Anthropic, OpenAI, Gemini, Groq, OpenRouter; pin one with `ANALYST_PROVIDER`.

Smaller or older models write worse SQL, so expect accuracy to vary by model. That is what the eval
is for: run it on two providers and compare.

**Gemini:** get a key from Google AI Studio and set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`). The agent talks to
Gemini's OpenAI-compatible endpoint. It sends tools without empty or unsupported schema keys and echoes Gemini's
"thought signatures" back on tool calls, as Gemini 3 models require. Free-tier rate limits are small, so the client
retries with backoff (up to 4 times) and each request times out after `ANALYST_TIMEOUT_S` (default 90 s).
Providers retire models while still listing them (`gemini-2.5-*` returned 404 for a new key), so the default model
falls back to the next one in a short list on a 404; a model you chose with `--model` is never swapped.
`analyst --list-models` shows what your key can see. Some listed models (`gemini-3.5-flash`) were far too slow to use.

The MCP server subprocess is started without any API keys in its environment.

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

- **accuracy (headline):** a small judge model (a cheaper model from the same provider, or `ANALYST_JUDGE_MODEL`) checks the agent's *final answer text*
  against the gold result. This matches what a user experiences, and it does not penalise an agent that runs the full
  ranking and names the winner, or runs a sanity-check query last.
- **data_found:** some query the agent ran returned exactly the gold result set (strict, order-insensitive,
  floats at 2 decimals, extra columns allowed). It shows whether the agent found the right data.
- `--no-judge` skips the judge calls and scores only the strict last-query match.

```powershell
python -m analyst.evals.run --limit 3        # try 3 first; this spends real API credits
python -m analyst.evals.run                  # all 24
python -m analyst.evals.run --provider openai --model gpt-4.1   # compare models and providers
```

Results (accuracy by tier, average steps, latency, cost per question) are written to `evals/results/`.
Rate limits and timeouts are retried and reported as `errors`, never silently scored as wrong answers.
`--rejudge results.json --judge-model <model>` re-grades saved answers without re-running the agent.

| Run | Provider / model | Accuracy | data_found | T1 | T2 | T3 | Avg steps | Avg time |
|---|---|---|---|---|---|---|---|---|
| 1 | Gemini `gemini-3.5-flash-lite` | 23/24 = 95.8% (the miss was a 429 rate limit) | 66.7% | 8/8 | 11/12 | 4/4 | 4.1 | 18 s |
| 2 | Gemini `gemini-3.5-flash-lite` | 23/24 = 95.8% (the miss was a judge error) | 70.8% | 8/8 | 11/12 | 4/4 | 4.1 | 22 s |

Read these numbers with their limits in mind:

- The judge is the same small model as the agent, so it is the weak link. In run 2 it accepted a Home & Garden
  rating of 3.52 against a gold 3.53, because the agent averaged over order items rather than orders. Treat the
  accuracy as an upper bound; `data_found` (exact result-set match) is the strict view.
- Run 2's only miss was the judge's mistake, not the agent's: it wrote Electronics revenue as "33.73 crore"
  (337.3 million, which is correct) and the judge misread crore as million. Small judges are unreliable on Indian
  number units, so the system prompt now asks for plain numbers with separators and no lakh/crore shorthand.
  Runs 1 and 2 were made before that prompt change.
- Only Gemini was run live. The Claude and OpenAI paths are covered by scripted offline tests (a fake Messages API and a fake
  Chat Completions server), not by a live run.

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
| `ANALYST_PROVIDER` | detected | `anthropic`, `openai`, `gemini`, `groq`, `openrouter`, `ollama`, `custom` |
| `ANALYST_MODEL` | provider default | model for the agent |
| `ANALYST_JUDGE_MODEL` | cheaper model of the provider | model that grades eval answers |
| `ANALYST_MAX_STEPS` | `15` | max model turns per question |
| `ANALYST_TIMEOUT_S` | `90` | per-request timeout for OpenAI-compatible providers |
| `ANALYST_FALLBACKS` | `1` | Claude only: `0` disables the server-side refusal fallback beta |
| `ANALYST_DB` | `data/shop.duckdb` | point the server at another DuckDB file |

## Layout

```
src/analyst/
  data.py        synthetic dataset -> DuckDB
  sqlguard.py    layer 1: static SQL validation
  tools.py       tool logic (layer 2: read-only connection), no MCP dependency
  mcp_server.py  MCP server wrapping tools.py
  providers.py   key/provider detection
  backends.py    Anthropic and OpenAI-compatible agent loops
  agent.py       MCP client + provider-agnostic agent
  cli.py         `analyst` command
  evals/         questions, scoring, runner
tests/           guard, tools, MCP over stdio, agent wiring, eval gold SQL
```

## Ideas to extend

- Retrieve only the relevant tables for large schemas instead of listing everything.
- Add a "cannot answer" tier to the eval (e.g. profit margin has no cost data).
- Add a Postgres or filesystem MCP server so the agent can analyse a user's own data.
- Add a Streamlit front end that shows the tool-call trace and renders charts.
