"""Lightweight LLMOps observability.

Every query is appended as one JSON line to logs/queries.jsonl with its latency,
the path the graph took, and whether a retry / web fallback / hallucination-flag
fired. scripts/make_report.py turns this log into an HTML report.

Wrap a query like:

    from src.reporting import record_query
    with record_query(question) as rec:
        result = answer(question)
        rec.attach(result)
"""
import json
import math
import os
import statistics
import time
import contextlib
from datetime import datetime, timezone

from dotenv import load_dotenv

load_dotenv()

LOG_DIR = os.getenv("LOG_DIR", "logs")
LOG_FILE = os.path.join(LOG_DIR, "queries.jsonl")


class _Rec:
    def __init__(self, question: str):
        self.row = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "latency_ms": None,
            "path": [],
            "retries": 0,
            "web_used": False,
            "grounded": True,
            "n_sources": 0,
            "error": None,
        }

    def attach(self, result: dict):
        self.row["path"] = result.get("path", [])
        self.row["retries"] = result.get("retries", 0)
        self.row["web_used"] = result.get("web_used", False)
        self.row["grounded"] = result.get("grounded", True)
        self.row["n_sources"] = len(result.get("sources", []))


@contextlib.contextmanager
def record_query(question: str):
    rec = _Rec(question)
    start = time.perf_counter()
    cancelled = False
    try:
        yield rec
    except GeneratorExit:  # the user pressed Stop mid-stream; not a query worth measuring
        cancelled = True
        raise
    except Exception as exc:  # noqa: BLE001 — we want every failure logged
        rec.row["error"] = str(exc)
        raise
    finally:
        rec.row["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
        if not cancelled:
            os.makedirs(LOG_DIR, exist_ok=True)
            with open(LOG_FILE, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec.row) + "\n")


def read_log():
    if not os.path.exists(LOG_FILE):
        return []
    with open(LOG_FILE, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def summarize(rows: list[dict]) -> dict:
    """The headline numbers, shared by the Reports screen and the HTML report."""
    lats = sorted(r["latency_ms"] for r in rows if r.get("latency_ms") is not None)
    return {
        "count": len(rows),
        "median_ms": statistics.median(lats) if lats else 0,
        "p95_ms": lats[math.ceil(0.95 * len(lats)) - 1] if lats else 0,  # nearest rank
        "rewrites": sum(r.get("retries", 0) > 0 for r in rows),
        "web": sum(bool(r.get("web_used")) for r in rows),
        "ungrounded": sum(not r.get("grounded", True) for r in rows),
        "errors": sum(bool(r.get("error")) for r in rows),
    }
