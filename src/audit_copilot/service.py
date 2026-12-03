"""Audit runs, paused reviews and reports: the layer the API (and the CLI) talk to.

State lives in three SQLite files in the state folder:
- ``runs.db``: audits and the latest state of each case
- ``checkpoints.db``: LangGraph checkpoints, so a paused case survives restarts
- ``decision_log.db``: the hash-chained decision log
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from audit_copilot.agents.cases import build_cases
from audit_copilot.agents.schemas import Case, Finding, ReviewDecision
from audit_copilot.data.source import AuditSource, LocalSource, source_from_env
from audit_copilot.decision_log import DecisionLog
from audit_copilot.graph import Deps, build_graph
from audit_copilot.guardrails.output import check_finding
from audit_copilot.llm.base import LLM
from audit_copilot.llm.recording import RecordingLLM
from audit_copilot.rag.index import PolicyIndex

AGENT_NODES = {"supervisor", "investigator", "policy", "assessor"}
OPEN_STATUSES = {"awaiting_review"}


class ServiceError(Exception):
    def __init__(self, status_code: int, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.details = details


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def split_review_id(review_id: str) -> tuple[str, str]:
    run_id, sep, case_id = review_id.partition(":")
    if not sep or not run_id or not case_id:
        raise ServiceError(404, f"unknown review {review_id!r}")
    return run_id, case_id


class AuditService:
    def __init__(
        self,
        data_db: str | Path | None,
        state_dir: str | Path,
        llm: LLM,
        index: PolicyIndex,
        *,
        contamination: float = 0.01,
        source: AuditSource | None = None,
    ) -> None:
        # Data comes from the local SQLite file, or from Databricks when a source is given.
        if source is None:
            if data_db is None:
                raise ValueError("give data_db or a source")
            source = LocalSource(data_db)
        self.source = source
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.llm = llm
        self.index = index
        self.contamination = contamination
        self.store = source.store
        self.log = DecisionLog(self.state_dir / "decision_log.db")
        self._runs = self.state_dir / "runs.db"
        self.checkpointer = SqliteSaver(
            sqlite3.connect(self.state_dir / "checkpoints.db", check_same_thread=False)
        )
        with closing(self._db()) as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS audits (
                    run_id TEXT PRIMARY KEY, created_at TEXT, finished_at TEXT, status TEXT,
                    llm TEXT, options TEXT, screening TEXT, cases_total INTEGER, error TEXT
                );
                CREATE TABLE IF NOT EXISTS cases (
                    run_id TEXT, case_id TEXT, seq INTEGER, status TEXT, needs_review INTEGER,
                    red_flag TEXT, risk_level TEXT, is_finding INTEGER, state TEXT,
                    trace_logged INTEGER DEFAULT 0, updated_at TEXT,
                    PRIMARY KEY (run_id, case_id)
                );
                """
            )

    @classmethod
    def from_env(cls) -> AuditService:
        from audit_copilot.llm import make_llm

        embedder = None
        if os.environ.get("AUDIT_EMBEDDINGS") == "azure":
            from audit_copilot.rag.embeddings import AzureOpenAIEmbedder

            embedder = AzureOpenAIEmbedder()
        return cls(
            None,
            os.environ.get("AUDIT_STATE_DIR", "data/state"),
            make_llm(os.environ.get("AUDIT_LLM", "fake")),
            PolicyIndex.from_folder(os.environ.get("AUDIT_POLICY_DIR") or None, embedder),
            source=source_from_env(),
        )

    # ------------------------------------------------------------------ storage

    def _db(self) -> sqlite3.Connection:
        con = sqlite3.connect(self._runs, timeout=30)
        con.row_factory = sqlite3.Row
        return con

    def _graph(self, run_id: str):
        def sink(case_id: str | None, event: dict[str, Any]) -> None:
            self.log.append(run_id, f"agent:{event['agent']}", "llm_call", event, case_id)

        deps = Deps(llm=RecordingLLM(self.llm, sink), store=self.store, index=self.index)
        return build_graph(deps, checkpointer=self.checkpointer, human_review=True)

    @staticmethod
    def _config(run_id: str, case_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": f"{run_id}/{case_id}"}, "recursion_limit": 60}

    def _audit_row(self, run_id: str) -> sqlite3.Row:
        with closing(self._db()) as con:
            row = con.execute("SELECT * FROM audits WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise ServiceError(404, f"unknown audit {run_id!r}")
        return row

    def _case_row(self, run_id: str, case_id: str) -> sqlite3.Row:
        with closing(self._db()) as con:
            row = con.execute(
                "SELECT * FROM cases WHERE run_id = ? AND case_id = ?", (run_id, case_id)
            ).fetchone()
        if row is None:
            raise ServiceError(404, f"unknown case {case_id!r} in audit {run_id!r}")
        return row

    def _save_case(self, graph, run_id: str, case_id: str, seq: int) -> str:
        snap = graph.get_state(self._config(run_id, case_id))
        values = dict(snap.values)
        paused = bool(snap.next)
        status = "awaiting_review" if paused else values.get("status", "awaiting_review")
        finding = values.get("finding") or {}
        prev = self._existing_trace_count(run_id, case_id)
        for event in values.get("trace", [])[prev:]:
            node = event["node"]
            if node in AGENT_NODES:
                actor = f"agent:{node}"
            elif node == "human_review":
                actor = f"reviewer:{event.get('reviewer')}"
            else:
                actor = f"system:{node}"
            self.log.append(run_id, actor, node, event, case_id)
        if paused:
            payload = [i.value for t in snap.tasks for i in t.interrupts]
            self.log.append(run_id, "system:human_review", "review_requested",
                            {"reasons": values.get("review_reasons", []),
                             "payload": payload[0] if payload else None}, case_id)
        state = {k: values.get(k) for k in (
            "case", "transactions", "investigation", "policy", "clauses", "finding",
            "guardrail", "needs_review", "review_reasons", "security_flags", "review", "status",
        )}
        state["status"] = status
        with closing(self._db()) as con:
            con.execute(
                "INSERT INTO cases (run_id, case_id, seq, status, needs_review, red_flag, "
                "risk_level, is_finding, state, trace_logged, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (run_id, case_id) DO UPDATE SET status = excluded.status, "
                "needs_review = excluded.needs_review, red_flag = excluded.red_flag, "
                "risk_level = excluded.risk_level, is_finding = excluded.is_finding, "
                "state = excluded.state, trace_logged = excluded.trace_logged, "
                "updated_at = excluded.updated_at",
                (run_id, case_id, seq, status, int(bool(values.get("needs_review"))),
                 finding.get("red_flag"), finding.get("risk_level"),
                 int(bool(finding.get("is_finding"))), json.dumps(state, default=str),
                 len(values.get("trace", [])), _now()),
            )
            con.commit()
        return status

    def _existing_trace_count(self, run_id: str, case_id: str) -> int:
        with closing(self._db()) as con:
            row = con.execute(
                "SELECT trace_logged FROM cases WHERE run_id = ? AND case_id = ?",
                (run_id, case_id),
            ).fetchone()
        return int(row["trace_logged"]) if row else 0

    def _refresh_status(self, run_id: str) -> str:
        with closing(self._db()) as con:
            audit = con.execute("SELECT status FROM audits WHERE run_id = ?",
                                (run_id,)).fetchone()
            if audit["status"] in ("running", "failed"):
                return audit["status"]
            pending = con.execute(
                "SELECT COUNT(*) FROM cases WHERE run_id = ? AND status = 'awaiting_review'",
                (run_id,),
            ).fetchone()[0]
            status = "awaiting_review" if pending else "completed"
            con.execute(
                "UPDATE audits SET status = ?, finished_at = CASE WHEN ? = 'completed' "
                "THEN COALESCE(finished_at, ?) ELSE NULL END WHERE run_id = ?",
                (status, status, _now(), run_id),
            )
            con.commit()
        return status

    # ------------------------------------------------------------------ audits

    def create_audit(self, *, limit: int | None = None, rules_only: bool = False) -> dict:
        run_id = f"AUD-{datetime.now(UTC):%Y%m%d}-{uuid.uuid4().hex[:6]}"
        options = {"limit": limit, "rules_only": rules_only, "contamination": self.contamination}
        with closing(self._db()) as con:
            con.execute(
                "INSERT INTO audits (run_id, created_at, status, llm, options, cases_total) "
                "VALUES (?, ?, 'running', ?, ?, 0)",
                (run_id, _now(), self.llm.name, json.dumps(options)),
            )
            con.commit()
        self.log.append(run_id, "system", "audit_started",
                        {"llm": self.llm.name, "options": options, "data": self.source.describe()})
        return self.get_audit(run_id)

    def run_audit(self, run_id: str) -> dict:
        options = json.loads(self._audit_row(run_id)["options"])
        try:
            result = self.source.screening(self.contamination)
            cases = build_cases(result)
            if options.get("rules_only"):
                cases = [c for c in cases if c.rules != ["anomaly"]]
            if options.get("limit"):
                cases = cases[: options["limit"]]
            screening = {
                "transactions": self.store.count_transactions(),
                "rule_flags": len(result.flags),
                "candidates": len(result.candidates),
                "cases": len(cases),
                "period": list(self.store.period()),
            }
            with closing(self._db()) as con:
                con.execute("UPDATE audits SET screening = ?, cases_total = ? WHERE run_id = ?",
                            (json.dumps(screening), len(cases), run_id))
                con.commit()
            self.log.append(run_id, "system:screening", "screening_done",
                            {**screening, "case_ids": [c.case_id for c in cases]})
            graph = self._graph(run_id)
            for seq, case in enumerate(cases):
                self._run_case(graph, run_id, case, seq)
        except Exception as e:  # recorded, then surfaced
            with closing(self._db()) as con:
                con.execute("UPDATE audits SET status = 'failed', error = ? WHERE run_id = ?",
                            (f"{type(e).__name__}: {e}", run_id))
                con.commit()
            self.log.append(run_id, "system", "audit_failed", {"error": str(e)})
            raise
        with closing(self._db()) as con:
            con.execute("UPDATE audits SET status = 'screened' WHERE run_id = ?", (run_id,))
            con.commit()
        status = self._refresh_status(run_id)
        self.log.append(run_id, "system", "audit_investigated", {"status": status})
        return self.get_audit(run_id)

    def _run_case(self, graph, run_id: str, case: Case, seq: int) -> None:
        cfg = self._config(run_id, case.case_id)
        try:
            graph.invoke({"case": case.model_dump()}, cfg)
            self._save_case(graph, run_id, case.case_id, seq)
        except Exception as e:
            # One broken case must not stop the audit: it goes to a human with the error.
            self.log.append(run_id, "system", "case_failed", {"error": f"{type(e).__name__}: {e}"},
                            case.case_id)
            state = {"case": case.model_dump(), "finding": None, "guardrail": None,
                     "needs_review": True, "review_reasons": [f"investigation failed: {e}"],
                     "security_flags": [], "review": None, "status": "failed"}
            with closing(self._db()) as con:
                con.execute(
                    "INSERT OR REPLACE INTO cases (run_id, case_id, seq, status, needs_review, "
                    "state, updated_at) VALUES (?, ?, ?, 'failed', 1, ?, ?)",
                    (run_id, case.case_id, seq, json.dumps(state), _now()),
                )
                con.commit()

    def start_audit(self, **options: Any) -> dict:
        audit = self.create_audit(**options)
        return self.run_audit(audit["run_id"])

    def list_audits(self) -> list[dict]:
        with closing(self._db()) as con:
            ids = [r["run_id"] for r in con.execute(
                "SELECT run_id FROM audits ORDER BY created_at DESC")]
        return [self.get_audit(i, with_cases=False) for i in ids]

    def get_audit(self, run_id: str, *, with_cases: bool = True) -> dict:
        row = self._audit_row(run_id)
        with closing(self._db()) as con:
            counts = {r["status"]: r["n"] for r in con.execute(
                "SELECT status, COUNT(*) AS n FROM cases WHERE run_id = ? GROUP BY status",
                (run_id,))}
        audit = {
            "run_id": run_id,
            "status": row["status"],
            "created_at": row["created_at"],
            "finished_at": row["finished_at"],
            "llm": row["llm"],
            "options": json.loads(row["options"] or "{}"),
            "screening": json.loads(row["screening"] or "null"),
            "cases_total": row["cases_total"],
            "cases_done": sum(counts.values()),
            "case_status": counts,
            "error": row["error"],
        }
        if with_cases:
            audit["cases"] = self.list_cases(run_id)
        return audit

    def list_cases(self, run_id: str) -> list[dict]:
        with closing(self._db()) as con:
            rows = con.execute("SELECT * FROM cases WHERE run_id = ? ORDER BY seq",
                               (run_id,)).fetchall()
        return [self._summary(r) for r in rows]

    @staticmethod
    def _summary(r: sqlite3.Row) -> dict:
        state = json.loads(r["state"])
        f = state.get("finding") or {}
        return {
            "case_id": r["case_id"],
            "review_id": f"{r['run_id']}:{r['case_id']}",
            "status": r["status"],
            "red_flag": f.get("red_flag") or ",".join(state["case"]["rules"]),
            "title": f.get("title"),
            "is_finding": f.get("is_finding"),
            "risk_level": f.get("risk_level"),
            "confidence": f.get("confidence"),
            "clauses": [c["ref"] for c in f.get("citations", []) if c["kind"] == "clause"],
            "txn_ids": state["case"]["txn_ids"],
            "review_reasons": state.get("review_reasons", []),
        }

    def get_case(self, run_id: str, case_id: str) -> dict:
        r = self._case_row(run_id, case_id)
        return {**self._summary(r), "state": json.loads(r["state"])}

    def case_states(self, run_id: str) -> list[dict]:
        with closing(self._db()) as con:
            rows = con.execute("SELECT state FROM cases WHERE run_id = ? ORDER BY seq",
                               (run_id,)).fetchall()
        return [json.loads(r["state"]) for r in rows]

    # ------------------------------------------------------------------ reviews

    def list_reviews(self, run_id: str | None = None) -> list[dict]:
        sql = "SELECT * FROM cases WHERE status = 'awaiting_review'"
        params: tuple = ()
        if run_id:
            sql += " AND run_id = ?"
            params = (run_id,)
        with closing(self._db()) as con:
            rows = con.execute(sql + " ORDER BY run_id, seq", params).fetchall()
        return [self._summary(r) for r in rows]

    def get_review(self, review_id: str) -> dict:
        run_id, case_id = split_review_id(review_id)
        return self.get_case(run_id, case_id)

    def submit_review(self, review_id: str, decision: ReviewDecision) -> dict:
        run_id, case_id = split_review_id(review_id)
        row = self._case_row(run_id, case_id)
        if row["status"] not in OPEN_STATUSES:
            raise ServiceError(409, f"{case_id} is not awaiting review (status {row['status']})")
        state = json.loads(row["state"])
        case = Case.model_validate(state["case"])

        if decision.decision == "approve":
            g = state.get("guardrail") or {}
            if state.get("finding") is None or not g.get("passed"):
                raise ServiceError(
                    409,
                    "this finding failed the citation guardrail and cannot be approved as is; "
                    "edit it with valid citations or reject it",
                    g.get("problems"),
                )
        if decision.decision == "edit":
            edited: Finding = decision.finding  # type: ignore[assignment]
            if edited.case_id != case_id:
                raise ServiceError(422, f"edited finding is for {edited.case_id}, not {case_id}")
            report = check_finding(edited, case=case, index=self.index, store=self.store)
            if not report.passed:
                raise ServiceError(422, "edited finding failed the guardrail", report.problems)

        decision = decision.model_copy(update={"reviewed_at": _now()})
        graph = self._graph(run_id)
        graph.invoke(Command(resume=decision.model_dump(mode="json")),
                     self._config(run_id, case_id))
        self._save_case(graph, run_id, case_id, row["seq"])
        self._refresh_status(run_id)
        return self.get_case(run_id, case_id)

    # ------------------------------------------------------------------ report and log

    def report_data(self, run_id: str, *, draft: bool = False):
        from audit_copilot.report.builder import build_report

        audit = self.get_audit(run_id, with_cases=False)
        if audit["status"] in ("running", "failed"):
            raise ServiceError(409, f"audit {run_id} is {audit['status']}")
        pending = audit["case_status"].get("awaiting_review", 0)
        if pending and not draft:
            raise ServiceError(
                409, f"{pending} case(s) still await review; review them or ask for a draft"
            )
        return build_report(audit, self.case_states(run_id), self.store, self.index,
                            self.log.verify(), draft=bool(pending))

    def report(self, run_id: str, fmt: str = "md", *, draft: bool = False) -> bytes | str | dict:
        from audit_copilot.report.markdown import render_markdown
        from audit_copilot.report.pdf import render_pdf

        data = self.report_data(run_id, draft=draft)
        if fmt == "md":
            out: bytes | str | dict = render_markdown(data)
        elif fmt == "pdf":
            out = render_pdf(data)
        elif fmt == "json":
            out = data.to_dict()
        else:
            raise ServiceError(400, f"unknown report format {fmt!r}; use md, pdf or json")
        self.log.append(run_id, "system", "report_generated",
                        {"format": fmt, "draft": data.draft, "findings": len(data.findings)})
        return out

    def decision_log(self, run_id: str, case_id: str | None = None,
                     limit: int | None = None) -> dict:
        self._audit_row(run_id)
        return {"integrity": self.log.verify(),
                "entries": self.log.entries(run_id, case_id, limit)}
