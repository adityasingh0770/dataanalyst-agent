"""Execution-accuracy scoring: compare result sets, never SQL text."""
from __future__ import annotations

import datetime as dt
from decimal import Decimal

from ..tools import QueryResult


def _norm(v):
    if v is None:
        return None
    if isinstance(v, (bool, int, float, Decimal)):
        return round(float(v), 2)
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()[:10]
    return str(v).strip().lower()


def _columns(res: QueryResult) -> list[list]:
    return [sorted((_norm(r[i]) for r in res.rows), key=str) for i in range(len(res.columns))]


def results_match(gold: QueryResult, candidate: QueryResult) -> bool:
    """True if the candidate has the same rows as gold.

    Order-insensitive. Floats compare at 2 decimals. The candidate may return
    extra columns (e.g. a name next to an id) and in a different order, but
    every gold column must appear in it with identical values.
    """
    if len(gold.rows) != len(candidate.rows):
        return False
    cand = _columns(candidate)
    used: set[int] = set()
    for gcol in _columns(gold):
        for j, ccol in enumerate(cand):
            if j not in used and ccol == gcol:
                used.add(j)
                break
        else:
            return False
    return True
