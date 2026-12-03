# Databricks notebook source
# MAGIC %md
# MAGIC Shared setup, run by the other notebooks with `%run ./_common`: puts the repository's
# MAGIC `src/` folder on the Python path and reads catalog, schema and volume from widgets.

# COMMAND ----------

import os
import sys

_src = os.path.abspath(os.path.join(os.getcwd(), "..", "..", "src"))
if _src not in sys.path:
    sys.path.insert(0, _src)

from audit_copilot.databricks.settings import DatabricksSettings  # noqa: E402

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "audit")
dbutils.widgets.text("volume", "raw")

settings = DatabricksSettings(
    catalog=dbutils.widgets.get("catalog"),
    schema=dbutils.widgets.get("schema"),
    volume=dbutils.widgets.get("volume"),
)
print(f"Unity Catalog schema: {settings.schema_name}, volume: {settings.volume_path}")
