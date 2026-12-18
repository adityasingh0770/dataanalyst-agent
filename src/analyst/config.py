"""Paths and limits shared by the MCP server, the agent and the eval harness."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.environ.get("ANALYST_DB", ROOT / "data" / "shop.duckdb"))
CHARTS_DIR = Path(os.environ.get("ANALYST_CHARTS", ROOT / "charts"))

MAX_ROWS = 100          # rows returned to the model per query
MAX_CHART_ROWS = 500    # rows plotted per chart
QUERY_TIMEOUT_S = 10    # wall-clock limit per query
