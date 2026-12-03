"""Where an audit gets its data: the local SQLite file or Databricks.

A source gives the service two things: ``store`` (what the investigator's tools query) and
``screening()`` (the screening result the cases are built from).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

from audit_copilot.data.store import load_sqlite
from audit_copilot.screening.pipeline import ScreeningResult, screen
from audit_copilot.tools.sql import TransactionStore


class AuditSource(Protocol):
    store: TransactionStore

    def describe(self) -> str: ...

    def screening(self, contamination: float = 0.01) -> ScreeningResult: ...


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


def source_from_env() -> AuditSource:
    """``AUDIT_SOURCE=databricks`` reads Unity Catalog; anything else reads ``AUDIT_DB``."""
    if os.environ.get("AUDIT_SOURCE", "local").lower() == "databricks":
        from audit_copilot.databricks.source import DatabricksSource

        return DatabricksSource()
    return LocalSource(os.environ.get("AUDIT_DB", "data/audit.db"))
