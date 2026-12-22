"""Optional SQLite persistence for request/feedback history."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path


class SQLiteStore:
    def __init__(self, path: str | Path = "router.db"):
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS requests (
                    request_id TEXT PRIMARY KEY, ts REAL, query TEXT, strategy TEXT,
                    features TEXT, reward REAL, cost_usd REAL, latency_ms REAL)"""
            )
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL,
                    request_id TEXT, reward REAL, source TEXT)"""
            )
            self._conn.commit()

    def log_request(self, request_id: str, query: str, strategy: str,
                    features: list[float], reward: float | None,
                    cost_usd: float, latency_ms: float) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO requests VALUES (?,?,?,?,?,?,?,?)",
                (request_id, time.time(), query, strategy, json.dumps(features),
                 reward, cost_usd, latency_ms),
            )
            self._conn.commit()

    def log_feedback(self, request_id: str, reward: float, source: str = "api") -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO feedback (ts, request_id, reward, source) VALUES (?,?,?,?)",
                (time.time(), request_id, reward, source),
            )
            self._conn.commit()

    def get_request(self, request_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT request_id, query, strategy, features FROM requests WHERE request_id=?",
                (request_id,),
            ).fetchone()
        if not row:
            return None
        return {"request_id": row[0], "query": row[1], "strategy": row[2],
                "features": json.loads(row[3])}

    def aggregate(self) -> dict:
        with self._lock:
            total, avg_cost, avg_lat = self._conn.execute(
                "SELECT COUNT(*), AVG(cost_usd), AVG(latency_ms) FROM requests"
            ).fetchone()
            by_strategy = dict(self._conn.execute(
                "SELECT strategy, COUNT(*) FROM requests GROUP BY strategy"
            ).fetchall())
            feedback_count = self._conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        return {
            "total_requests": total or 0,
            "avg_cost_usd": avg_cost or 0.0,
            "avg_latency_ms": avg_lat or 0.0,
            "requests_by_strategy": by_strategy,
            "feedback_events": feedback_count,
        }
