"""Where an audit gets its data: the local SQLite file or Databricks.

A source gives the service two things: ``store`` (what the investigator's tools query) and
``screening()`` (the screening result the cases are built from).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

import pandas as pd

from audit_copilot.data.store import load_sqlite
from audit_copilot.screening.pipeline import ScreeningResult, screen
from audit_copilot.tools.sql import TransactionStore


class AuditSource(Protocol):
    store: TransactionStore

    def describe(self) -> str: ...

    def screening(self, contamination: float = 0.01) -> ScreeningResult: ...

    def tables(self) -> tuple[pd.DataFrame, pd.DataFrame]: ...


class LocalSource:
    """The SQLite file written by ``audit-copilot generate``; screening runs in pandas."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"{self.path} not found; run `audit-copilot generate`")
        self.store = TransactionStore.open(self.path)

    def describe(self) -> str:
        return str(self.path)

    def screening(self, contamination: float = 0.01) -> ScreeningResult:
        ds = load_sqlite(self.path)
        return screen(ds.transactions, ds.vendors, contamination=contamination)

    def tables(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Transactions and vendors as DataFrames (for dashboards)."""
        ds = load_sqlite(self.path)
        return ds.transactions, ds.vendors


def source_from_env() -> AuditSource:
    """``AUDIT_SOURCE=databricks`` reads Unity Catalog; anything else reads ``AUDIT_DB``."""
    if os.environ.get("AUDIT_SOURCE", "local").lower() == "databricks":
        from audit_copilot.databricks.source import DatabricksSource

        return DatabricksSource()
    return LocalSource(os.environ.get("AUDIT_DB", "data/audit.db"))


def databricks_configured() -> bool:
    """True when the settings a SQL warehouse connection needs are in the environment."""
    return all(os.environ.get(k) for k in
               ("DATABRICKS_HOST", "DATABRICKS_HTTP_PATH", "DATABRICKS_TOKEN"))
