# Databricks notebook source
# MAGIC %md
# MAGIC # 4 · Gold: anomaly model
# MAGIC Trains the Isolation Forest on the silver transactions, writes `gold_anomaly_scores`,
# MAGIC logs the run with MLflow and registers the model in Unity Catalog.

# COMMAND ----------

# MAGIC %pip install -q "mlflow>=2.16" "scikit-learn>=1.4"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

from audit_copilot.databricks.medallion import build_anomaly_scores

summary = build_anomaly_scores(spark, settings, contamination=0.01, log_mlflow=True)
print(summary)
display(
    spark.table(settings.table("gold_anomaly_scores"))
    .orderBy("anomaly_score", ascending=False)
    .limit(20)
)
