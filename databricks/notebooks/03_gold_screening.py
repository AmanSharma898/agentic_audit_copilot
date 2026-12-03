# Databricks notebook source
# MAGIC %md
# MAGIC # 3 · Gold: screening rules
# MAGIC The six red-flag rules as Spark SQL; every flag cites the policy clause it enforces.
# MAGIC The last cell checks the result against the planted ground truth.

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

from audit_copilot.databricks.medallion import build_gold_flags, check_ground_truth, rule_queries

print(build_gold_flags(spark, settings))
display(spark.table(settings.table("gold_flags")))

# COMMAND ----------

# MAGIC %md
# MAGIC One of the rules as SQL, to read or adapt:

# COMMAND ----------

print(rule_queries(settings)["duplicate_payment"])

# COMMAND ----------

gt = check_ground_truth(spark, settings)
display(gt)
assert (gt.caught == gt.planted).all(), "a planted case was missed"
