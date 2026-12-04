# Databricks notebook source
# MAGIC %md
# MAGIC # 0 · Setup
# MAGIC Creates the schema and the volume for the raw files in Unity Catalog, and puts the
# MAGIC synthetic company's four CSV files into the volume.
# MAGIC
# MAGIC With the `generate_seed` parameter set (default 42), this notebook generates the data
# MAGIC itself, so the whole pipeline runs inside Databricks with nothing to upload. Leave it
# MAGIC empty to keep files you uploaded yourself, either with `audit-copilot databricks upload`
# MAGIC from your laptop or by hand: **Catalog → workspace → audit → raw → Upload to this volume**.

# COMMAND ----------

# MAGIC %pip install -q "faker>=24"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

from audit_copilot.databricks.medallion import create_schema

create_schema(spark, settings)

dbutils.widgets.text("generate_seed", "42")
seed = dbutils.widgets.get("generate_seed").strip()
if seed:
    from audit_copilot.data import generate, save_csv

    ds = generate(int(seed))
    save_csv(ds, settings.volume_path)  # volumes are mounted as files under /Volumes
    print(f"Generated the synthetic company with seed {seed}: {len(ds.transactions):,} "
          f"transactions, {ds.ground_truth.case_id.nunique()} planted cases")
else:
    print("generate_seed is empty: using the CSV files already in the volume")

display(dbutils.fs.ls(settings.volume_path))
