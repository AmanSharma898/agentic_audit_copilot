"""Append-only decision log: every model call, tool call, verdict and reviewer decision.

This is the audit evidence for how each finding came about, and the record keeping the
EU AI Act asks of high-risk systems (Art. 12), applied here voluntarily. Each entry stores the
hash of the previous one, so any later change or deletion breaks the chain and ``verify()``
reports where.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GENESIS = "0" * 64


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _hash(prev: str, ts: str, run_id: str, case_id: str | None, actor: str, action: str,
          details: str) -> str:
    body = json.dumps([prev, ts, run_id, case_id, actor, action, details], ensure_ascii=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class DecisionLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._con = sqlite3.connect(self.path, check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        self._con.executescript(
            """
            CREATE TABLE IF NOT EXISTS decision_log (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                run_id TEXT NOT NULL,
                case_id TEXT,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                details TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                hash TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_log_run ON decision_log(run_id, case_id);
            """
        )

    def append(self, run_id: str, actor: str, action: str, details: dict[str, Any] | None = None,
               case_id: str | None = None) -> int:
        payload = json.dumps(details or {}, ensure_ascii=False, default=str, sort_keys=True)
        with self._lock:
            row = self._con.execute(
                "SELECT hash FROM decision_log ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            prev = row["hash"] if row else GENESIS
            ts = _now()
            h = _hash(prev, ts, run_id, case_id, actor, action, payload)
            cur = self._con.execute(
                "INSERT INTO decision_log (ts, run_id, case_id, actor, action, details, "
                "prev_hash, hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (ts, run_id, case_id, actor, action, payload, prev, h),
            )
            self._con.commit()
            return int(cur.lastrowid)

    def entries(self, run_id: str | None = None, case_id: str | None = None,
                limit: int | None = None) -> list[dict[str, Any]]:
        sql, params = "SELECT * FROM decision_log WHERE 1=1", []
        if run_id:
            sql += " AND run_id = ?"
            params.append(run_id)
        if case_id:
            sql += " AND case_id = ?"
            params.append(case_id)
        sql += " ORDER BY seq"
        if limit:
            sql += " LIMIT ?"
            params.append(limit)
        with self._lock:
            rows = self._con.execute(sql, params).fetchall()
        return [{**dict(r), "details": json.loads(r["details"])} for r in rows]

    def verify(self) -> dict[str, Any]:
        """Recompute the whole chain. Returns ``{"ok": bool, "entries": n, "broken_at": seq}``."""
        with self._lock:
            rows = self._con.execute("SELECT * FROM decision_log ORDER BY seq").fetchall()
        prev = GENESIS
        for r in rows:
            expected = _hash(prev, r["ts"], r["run_id"], r["case_id"], r["actor"], r["action"],
                             r["details"])
            if r["prev_hash"] != prev or r["hash"] != expected:
                return {"ok": False, "entries": len(rows), "broken_at": r["seq"]}
            prev = r["hash"]
        return {"ok": True, "entries": len(rows), "broken_at": None}
