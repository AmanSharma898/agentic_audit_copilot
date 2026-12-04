"""Audit data from Databricks: the agents read the silver tables, and screening results come
from the gold tables the medallion pipeline wrote."""

from __future__ import annotations

import pandas as pd

from audit_copilot.data.backends import DatabricksSqlBackend, SqlBackend
from audit_copilot.databricks.settings import GOLD_FLAGS, GOLD_SCORES, DatabricksSettings
from audit_copilot.screening.pipeline import ScreeningResult, combine
from audit_copilot.screening.rules import RULES, Flag
from audit_copilot.tools.sql import TX_COLUMNS, TransactionStore

_RULE_ORDER = {name: i for i, name in enumerate(RULES)}


class DatabricksSource:
    def __init__(
        self, settings: DatabricksSettings | None = None, backend: SqlBackend | None = None
    ) -> None:
        self.settings = settings or DatabricksSettings.from_env()
        self.backend = backend or DatabricksSqlBackend()
        self.store = TransactionStore(self.backend, self.settings.store_tables())

    def describe(self) -> str:
        return f"databricks:{self.settings.schema_name}"

    def screening(self, contamination: float | None = None) -> ScreeningResult:
        """Read the gold tables. ``contamination`` is set when the model is trained on
        Databricks, so it is ignored here."""
        s = self.settings
        rows = self.backend.rows(
            f"SELECT rule, txn_ids, clause, severity, reason FROM {s.table(GOLD_FLAGS)}"
        )
        flags = sorted(
            (
                Flag(rule=r["rule"], txn_ids=tuple(r["txn_ids"]), clause=r["clause"],
                     severity=r["severity"], reason=r["reason"])
                for r in rows
            ),
            key=lambda f: (_RULE_ORDER.get(f.rule, len(_RULE_ORDER)), f.txn_ids),
        )
        scores = pd.DataFrame(
            self.backend.rows(
                f"SELECT txn_id, anomaly_score, is_anomaly FROM {s.table(GOLD_SCORES)} "
                "ORDER BY txn_id"
            ),
            columns=["txn_id", "anomaly_score", "is_anomaly"],
        )
        if scores.empty:
            raise RuntimeError(
                f"{s.table(GOLD_SCORES)} is empty; run the Databricks pipeline first"
            )
        scores["anomaly_score"] = scores["anomaly_score"].astype(float)
        scores["is_anomaly"] = scores["is_anomaly"].astype(bool)
        return combine(flags, scores)

    def tables(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Silver transactions and vendors as DataFrames (for dashboards), with the same
        column types as the local SQLite version."""
        s = self.settings
        tx = pd.DataFrame(self.backend.rows(
            f"SELECT {TX_COLUMNS} FROM {s.table('silver_transactions')} ORDER BY txn_id"
        ))
        vendors = pd.DataFrame(self.backend.rows(
            f"SELECT * FROM {s.table('silver_vendors')} ORDER BY vendor_id"
        ))
        if tx.empty:
            raise RuntimeError(
                f"{s.table('silver_transactions')} is empty; run the Databricks pipeline first"
            )
        for col in ("booked_at", "approved_at"):
            tx[col] = pd.to_datetime(tx[col])
        tx["amount_eur"] = tx["amount_eur"].astype(float)
        tx["nights"] = pd.to_numeric(tx["nights"]).astype("Int64")
        return tx, vendors

    def ground_truth(self) -> pd.DataFrame:
        """The planted cases, from the bronze table (for ``--evaluate``)."""
        gt = pd.DataFrame(self.backend.rows(
            "SELECT case_id, red_flag, clause, txn_id, `primary` "
            f"FROM {self.settings.table('bronze_ground_truth')}"
        ))
        gt["primary"] = gt["primary"].astype(str).str.lower() == "true"
        return gt
