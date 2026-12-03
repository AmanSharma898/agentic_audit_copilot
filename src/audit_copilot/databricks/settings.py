"""Where the Audit Copilot lives in Unity Catalog: catalog, schema, volume and table names."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Medallion tables written by the pipeline.
BRONZE = ("employees", "vendors", "transactions", "ground_truth")
SILVER = ("employees", "vendors", "transactions")
GOLD_FLAGS = "gold_flags"
GOLD_SCORES = "gold_anomaly_scores"


@dataclass(frozen=True)
class DatabricksSettings:
    catalog: str = "workspace"  # the default catalog of Databricks Free Edition
    schema: str = "audit"
    volume: str = "raw"
    model_name: str = "audit_anomaly_model"

    def __post_init__(self) -> None:
        for name in ("catalog", "schema", "volume", "model_name"):
            if not _IDENT.match(getattr(self, name)):
                raise ValueError(f"invalid Unity Catalog name for {name}: {getattr(self, name)!r}")

    @classmethod
    def from_env(cls) -> DatabricksSettings:
        """``DATABRICKS_CATALOG``, ``DATABRICKS_SCHEMA``, ``DATABRICKS_VOLUME``."""
        return cls(
            catalog=os.environ.get("DATABRICKS_CATALOG", cls.catalog),
            schema=os.environ.get("DATABRICKS_SCHEMA", cls.schema),
            volume=os.environ.get("DATABRICKS_VOLUME", cls.volume),
        )

    @property
    def schema_name(self) -> str:
        return f"{self.catalog}.{self.schema}"

    def table(self, name: str) -> str:
        return f"{self.catalog}.{self.schema}.{name}"

    @property
    def volume_path(self) -> str:
        return f"/Volumes/{self.catalog}/{self.schema}/{self.volume}"

    @property
    def model_full_name(self) -> str:
        return self.table(self.model_name)

    def store_tables(self) -> dict[str, str]:
        """The silver tables the investigator's SQL tools read."""
        return {name: self.table(f"silver_{name}") for name in SILVER}
