# Databricks notebook source
# MAGIC %md
# MAGIC # 5 · Explore: history, time travel, lineage
# MAGIC Delta keeps every version of a table, so an auditor can see exactly which data a
# MAGIC finding was based on. Lineage is in **Catalog Explorer → gold_flags → Lineage**.

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

display(spark.sql(f"DESCRIBE HISTORY {settings.table('gold_flags')}"))

# COMMAND ----------

display(spark.sql(f"SELECT * FROM {settings.table('gold_flags')} VERSION AS OF 0"))

# COMMAND ----------

display(spark.sql(f"""
    SELECT rule, severity, COUNT(*) AS flags
    FROM {settings.table('gold_flags')}
    GROUP BY rule, severity
    ORDER BY rule, severity
"""))
