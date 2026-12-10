"""Session-scoped trace ledger. One cookie sees only its own runs."""

from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from neuroroute.runtime import ROOT

_LOCK = threading.Lock()


def path() -> Path:
    override = os.environ.get("NEUROROUTE_LEDGER")
    if override:
        return Path(override)
    target = ROOT / "data" / "ledger.sqlite"
    try:
        target.parent.mkdir(exist_ok=True)
        return target
    except OSError:
        return Path(os.environ.get("TMPDIR", "/tmp")) / "neuroroute-ledger.sqlite"


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(path(), timeout=5, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS traces (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            query TEXT NOT NULL,
            risk TEXT,
            abstained INTEGER NOT NULL,
            confidence REAL,
            cost_usd REAL,
            latency_ms REAL,
            payload TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS traces_session ON traces(session_id, created_at)")
    return conn


def save(session_id: str, trace_id: str, payload_json: str, summary: dict) -> None:
    with _LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO traces
                    (id, session_id, created_at, query, risk, abstained, confidence, cost_usd, latency_ms, payload)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    session_id,
                    datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    summary.get("query") or "",
                    summary.get("risk"),
                    1 if summary.get("abstained") else 0,
                    summary.get("confidence"),
                    summary.get("cost_usd"),
                    summary.get("latency_ms"),
                    payload_json,
                ),
            )
            conn.commit()
        finally:
            conn.close()


def list_session(session_id: str, limit: int = 40) -> list[dict]:
    with _LOCK:
        conn = _connect()
        try:
            rows = conn.execute(
                """
                SELECT id, created_at, query, risk, abstained, confidence, cost_usd, latency_ms
                FROM traces
                WHERE session_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (session_id, int(limit)),
            ).fetchall()
        finally:
            conn.close()
    return [dict(row) for row in rows]


def get_owned(session_id: str, trace_id: str) -> dict | None:
    with _LOCK:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT payload FROM traces WHERE id = ? AND session_id = ?",
                (trace_id, session_id),
            ).fetchone()
        finally:
            conn.close()
    if row is None:
        return None
    import json
    return json.loads(row["payload"])
