# Databricks notebook source
# MAGIC %md
# MAGIC # 0 · Setup
# MAGIC Creates the schema and the volume for the raw files in Unity Catalog.
# MAGIC
# MAGIC Then put the four CSV files from `audit-copilot generate` into the volume, either
# MAGIC with `audit-copilot databricks upload` from your laptop or by hand:
# MAGIC **Catalog → workspace → audit → raw → Upload to this volume**.

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

from audit_copilot.databricks.medallion import create_schema

create_schema(spark, settings)
display(dbutils.fs.ls(settings.volume_path))
