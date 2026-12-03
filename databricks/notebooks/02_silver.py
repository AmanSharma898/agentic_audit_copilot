# Databricks notebook source
# MAGIC %md
# MAGIC # 2 · Silver
# MAGIC Typed and de-duplicated tables. Vendor IBANs are masked here, so personal data never
# MAGIC reaches gold tables, dashboards, models or the agents (data minimisation).

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

from audit_copilot.databricks.medallion import build_silver

print(build_silver(spark, settings))
display(spark.table(settings.table("silver_vendors")).limit(5))
