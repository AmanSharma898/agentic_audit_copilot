"""SQL backends behind the transaction store.

The investigator's tools run the same SQL against three engines:

- ``SqliteBackend``: the local SQLite file (tests, CI, the offline demo).
- ``DatabricksSqlBackend``: a Databricks SQL warehouse through ``databricks-sql-connector``.
- ``SparkBackend``: a Spark session, e.g. inside a Databricks notebook or a local test.

All queries use named parameters (``:name``), which all three engines understand, and every
backend returns plain Python values (ISO strings for timestamps, floats for decimals), so the
agents see the same data whichever engine answers.
"""

from __future__ import annotations

import datetime as dt
import os
import sqlite3
import threading
from decimal import Decimal
from typing import Any, Protocol


class SqlBackend(Protocol):
    def rows(self, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]: ...


def normalize(value: Any) -> Any:
    """Convert engine-specific values to the plain types the SQLite store returns."""
    if isinstance(value, dt.datetime):
        return value.replace(tzinfo=None).isoformat(timespec="seconds")
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if hasattr(value, "tolist"):  # numpy arrays and scalars from Arrow-based results
        return normalize(value.tolist())
    if isinstance(value, (list, tuple)):
        return [normalize(v) for v in value]
    return value


class SqliteBackend:
    def __init__(self, con: sqlite3.Connection) -> None:
        self.con = con
        self.con.row_factory = sqlite3.Row
        self._lock = threading.Lock()  # the API serves requests from several threads

    def rows(self, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self.con.execute(sql, params or {}).fetchall()]


class DatabricksSqlBackend:
    """A Databricks SQL warehouse. Settings come from arguments or the environment:
    ``DATABRICKS_HOST`` (e.g. ``dbc-1234.cloud.databricks.com``), ``DATABRICKS_HTTP_PATH``
    (the warehouse's HTTP path) and ``DATABRICKS_TOKEN`` (a personal access token)."""

    def __init__(
        self,
        *,
        host: str | None = None,
        http_path: str | None = None,
        token: str | None = None,
        connection: Any | None = None,
    ) -> None:
        self._lock = threading.Lock()
        if connection is not None:
            self.connection = connection
            return
        settings = {
            "DATABRICKS_HOST": host or os.environ.get("DATABRICKS_HOST", ""),
            "DATABRICKS_HTTP_PATH": http_path or os.environ.get("DATABRICKS_HTTP_PATH", ""),
            "DATABRICKS_TOKEN": token or os.environ.get("DATABRICKS_TOKEN", ""),
        }
        missing = [k for k, v in settings.items() if not v]
        if missing:
            raise RuntimeError("Databricks is not configured; set " + ", ".join(missing))
        try:
            from databricks import sql as dbsql
        except ImportError as e:  # pragma: no cover - depends on the optional extra
            raise RuntimeError(
                'databricks-sql-connector is missing; pip install -e ".[databricks]"'
            ) from e
        hostname = settings["DATABRICKS_HOST"].removeprefix("https://").rstrip("/")
        self.connection = dbsql.connect(
            server_hostname=hostname,
            http_path=settings["DATABRICKS_HTTP_PATH"],
            access_token=settings["DATABRICKS_TOKEN"],
        )

    def rows(self, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        with self._lock, self.connection.cursor() as cur:
            cur.execute(sql, params or {})
            cols = [d[0] for d in cur.description]
            return [
                {c: normalize(v) for c, v in zip(cols, r, strict=True)} for r in cur.fetchall()
            ]


class SparkBackend:
    """A Spark session (Databricks notebook, job, or a local session in tests)."""

    def __init__(self, spark: Any) -> None:
        self.spark = spark
        self._lock = threading.Lock()

    def rows(self, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        with self._lock:
            result = self.spark.sql(sql, args=params) if params else self.spark.sql(sql)
            return [{k: normalize(v) for k, v in r.asDict().items()} for r in result.collect()]
