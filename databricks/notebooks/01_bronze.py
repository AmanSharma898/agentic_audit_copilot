# Databricks notebook source
# MAGIC %md
# MAGIC # 1 · Bronze
# MAGIC Loads every CSV file from the volume as a Delta table, unchanged and all text,
# MAGIC so the raw data can always be reprocessed.

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

from audit_copilot.databricks.medallion import load_bronze

counts = load_bronze(spark, settings)
print(counts)
display(spark.table(settings.table("bronze_transactions")).limit(10))
