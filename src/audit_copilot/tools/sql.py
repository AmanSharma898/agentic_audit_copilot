"""Read-only access to the transaction store, with the investigator's tools on top.

The store runs the same SQL on SQLite (local) or Databricks (a SQL warehouse or a Spark
session); see ``audit_copilot.data.backends``. On Databricks it reads the cleaned silver
tables of the medallion pipeline.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from audit_copilot.data.backends import SparkBackend, SqlBackend, SqliteBackend
from audit_copilot.data.generator import Dataset
from audit_copilot.data.store import write_tables
from audit_copilot.llm.base import ToolSpec
from audit_copilot.tools.base import Tool

MAX_ROWS = 50
TX_COLUMNS = (
    "txn_id, txn_type, booked_at, amount_eur, vendor_id, vendor_name, vendor_country, "
    "invoice_no, requester_id, approver_id, approved_at, expense_category, nights, description"
)
LOCAL_TABLES = {"transactions": "transactions", "vendors": "vendors", "employees": "employees"}


class TransactionStore:
    def __init__(self, backend: SqlBackend, tables: dict[str, str] | None = None) -> None:
        self.backend = backend
        t = {**LOCAL_TABLES, **(tables or {})}
        self.t_tx, self.t_vendors, self.t_employees = (
            t["transactions"], t["vendors"], t["employees"]
        )

    @classmethod
    def open(cls, path: str | Path) -> TransactionStore:
        uri = f"file:{Path(path).resolve()}?mode=ro"
        return cls(SqliteBackend(sqlite3.connect(uri, uri=True, check_same_thread=False)))

    @classmethod
    def from_dataset(cls, ds: Dataset) -> TransactionStore:
        con = sqlite3.connect(":memory:", check_same_thread=False)
        write_tables(ds, con)
        return cls(SqliteBackend(con))

    @classmethod
    def databricks(cls, settings=None, backend: SqlBackend | None = None) -> TransactionStore:
        """The silver tables in Unity Catalog, through a SQL warehouse by default."""
        from audit_copilot.data.backends import DatabricksSqlBackend
        from audit_copilot.databricks.settings import DatabricksSettings

        s = settings or DatabricksSettings.from_env()
        return cls(backend or DatabricksSqlBackend(), s.store_tables())

    @classmethod
    def spark(cls, spark, settings=None) -> TransactionStore:
        """The silver tables through a Spark session (notebooks, local tests)."""
        from audit_copilot.databricks.settings import DatabricksSettings

        s = settings or DatabricksSettings.from_env()
        return cls(SparkBackend(spark), s.store_tables())

    def _rows(self, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        return self.backend.rows(sql, params)

    # ----- lookups used by code -----

    def get_transactions(self, txn_ids: list[str]) -> list[dict[str, Any]]:
        if not txn_ids:
            return []
        params = {f"t{i}": t for i, t in enumerate(txn_ids)}
        marks = ", ".join(f":{k}" for k in params)
        return self._rows(
            f"SELECT {TX_COLUMNS} FROM {self.t_tx} WHERE txn_id IN ({marks}) "
            "ORDER BY booked_at",
            params,
        )

    def period(self) -> tuple[str, str]:
        r = self._rows(f"SELECT MIN(booked_at) AS a, MAX(booked_at) AS b FROM {self.t_tx}")[0]
        return (r["a"] or "")[:10], (r["b"] or "")[:10]

    def count_transactions(self) -> int:
        return int(self._rows(f"SELECT COUNT(*) AS n FROM {self.t_tx}")[0]["n"])

    def existing_txn_ids(self, txn_ids: list[str]) -> set[str]:
        return {r["txn_id"] for r in self.get_transactions(list(set(txn_ids)))}

    # ----- agent tools -----

    def query_transactions(
        self,
        vendor_id: str | None = None,
        requester_id: str | None = None,
        approver_id: str | None = None,
        txn_type: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        min_amount: float | None = None,
        max_amount: float | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        where: list[str] = []
        params: dict[str, Any] = {}
        for col, val in (
            ("vendor_id", vendor_id),
            ("requester_id", requester_id),
            ("approver_id", approver_id),
            ("txn_type", txn_type),
        ):
            if val:
                where.append(f"{col} = :{col}")
                params[col] = val
        if date_from:
            where.append("booked_at >= :date_from")
            params["date_from"] = date_from
        if date_to:
            where.append("booked_at <= :date_to")
            params["date_to"] = date_to + "T23:59:59" if len(date_to) == 10 else date_to
        if min_amount is not None:
            where.append("amount_eur >= :min_amount")
            params["min_amount"] = float(min_amount)
        if max_amount is not None:
            where.append("amount_eur <= :max_amount")
            params["max_amount"] = float(max_amount)
        if not where:
            raise ValueError("give at least one filter")
        clause = " AND ".join(where)
        stats = self._rows(
            f"SELECT COUNT(*) AS n, COALESCE(SUM(amount_eur), 0) AS total "
            f"FROM {self.t_tx} WHERE {clause}",
            params,
        )[0]
        limit = max(1, min(int(limit), MAX_ROWS))
        rows = self._rows(
            f"SELECT {TX_COLUMNS} FROM {self.t_tx} WHERE {clause} ORDER BY booked_at "
            f"LIMIT {limit}",
            params,
        )
        return {
            "total_matching": stats["n"],
            "total_amount_eur": round(stats["total"], 2),
            "returned": len(rows),
            "transactions": rows,
        }

    def get_vendor(self, vendor_id: str) -> dict[str, Any]:
        p = {"v": vendor_id}
        rows = self._rows(f"SELECT * FROM {self.t_vendors} WHERE vendor_id = :v", p)
        stats = self._rows(
            "SELECT COUNT(*) AS n, COALESCE(SUM(amount_eur), 0) AS total, MIN(booked_at) AS first, "
            f"MAX(booked_at) AS last FROM {self.t_tx} WHERE vendor_id = :v",
            p,
        )[0]
        activity = {
            "transactions": stats["n"],
            "total_amount_eur": round(stats["total"], 2),
            "first_booking": stats["first"],
            "last_booking": stats["last"],
        }
        if not rows:
            return {"vendor_id": vendor_id, "in_master_data": False, "activity": activity}
        return {**rows[0], "in_master_data": True, "activity": activity}

    def get_employee(self, employee_id: str) -> dict[str, Any]:
        p = {"e": employee_id}
        rows = self._rows(f"SELECT * FROM {self.t_employees} WHERE employee_id = :e", p)
        if not rows:
            return {"employee_id": employee_id, "found": False}
        emp = rows[0]
        if emp.get("approval_limit_eur") is None and emp["role"] == "cfo":
            emp["approval_limit_eur"] = "unlimited"
        stats = self._rows(
            "SELECT "
            "SUM(CASE WHEN requester_id = :e THEN 1 ELSE 0 END) AS requested, "
            "SUM(CASE WHEN approver_id = :e THEN 1 ELSE 0 END) AS approved, "
            "SUM(CASE WHEN requester_id = :e AND approver_id = :e THEN 1 ELSE 0 END) AS self "
            f"FROM {self.t_tx}",
            p,
        )[0]
        return {
            **emp,
            "found": True,
            "requested_count": stats["requested"] or 0,
            "approved_count": stats["approved"] or 0,
            "self_approved_count": stats["self"] or 0,
        }

    def tools(self) -> list[Tool]:
        return [
            Tool(
                ToolSpec(
                    "query_transactions",
                    "Search transactions by vendor, requester, approver, type, booking date "
                    "range (YYYY-MM-DD) or amount range. Returns totals and up to `limit` rows.",
                    {
                        "type": "object",
                        "properties": {
                            "vendor_id": {"type": "string"},
                            "requester_id": {"type": "string"},
                            "approver_id": {"type": "string"},
                            "txn_type": {"type": "string", "enum": ["invoice", "expense"]},
                            "date_from": {"type": "string"},
                            "date_to": {"type": "string"},
                            "min_amount": {"type": "number"},
                            "max_amount": {"type": "number"},
                            "limit": {"type": "integer", "minimum": 1, "maximum": MAX_ROWS},
                        },
                    },
                ),
                self.query_transactions,
            ),
            Tool(
                ToolSpec(
                    "get_vendor",
                    "Vendor master record (country, category, onboarding date), whether the "
                    "vendor is in the master data, and its payment activity.",
                    {
                        "type": "object",
                        "properties": {"vendor_id": {"type": "string"}},
                        "required": ["vendor_id"],
                    },
                ),
                self.get_vendor,
            ),
            Tool(
                ToolSpec(
                    "get_employee",
                    "Employee role, department, manager, approval limit and how many payments "
                    "they requested, approved and approved for themselves.",
                    {
                        "type": "object",
                        "properties": {"employee_id": {"type": "string"}},
                        "required": ["employee_id"],
                    },
                ),
                self.get_employee,
            ),
        ]
