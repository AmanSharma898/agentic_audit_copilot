"""Medallion pipeline on Databricks: raw CSV files -> bronze -> silver -> gold.

- **Bronze**: the generator's CSV files from a Unity Catalog volume, loaded unchanged.
- **Silver**: typed, de-duplicated; vendor IBANs are masked so they never flow downstream.
- **Gold**: ``gold_flags`` (the six screening rules, each flag citing its clause) and
  ``gold_anomaly_scores`` (the Isolation Forest, tracked with MLflow and registered in
  Unity Catalog).

The rules are Spark SQL with the limits from ``config.py``, so they match the local pandas
rules exactly (``tests/test_databricks.py`` checks that). Split invoices need a sequential
clustering step: Spark SQL narrows the invoices to the band just below the approval limit,
and the same Python function as locally clusters that small set on the driver.

Every function takes a Spark session, so the code runs in Databricks notebooks and jobs and
in a local Spark session in the tests.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from audit_copilot import config
from audit_copilot.databricks.settings import (
    BRONZE,
    GOLD_FLAGS,
    GOLD_SCORES,
    DatabricksSettings,
)
from audit_copilot.screening.anomaly import fit_anomaly_model, score_frame
from audit_copilot.screening.rules import split_invoices

FLAG_SCHEMA = "rule string, txn_ids array<string>, clause string, severity string, reason string"


def _eur(col: str) -> str:
    """SQL for the same 'EUR 1,234.56' text the local rules write."""
    return f"concat('EUR ', format_number({col}, 2))"


# ---------------------------------------------------------------- setup and bronze


def _write(df: Any, table: str) -> None:
    """Overwrite a managed table (Delta on Databricks)."""
    df.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(table)


def create_schema(spark: Any, s: DatabricksSettings, *, with_volume: bool = True) -> None:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {s.schema_name}")
    if with_volume:  # volumes exist only in Unity Catalog, not in a local Spark session
        spark.sql(f"CREATE VOLUME IF NOT EXISTS {s.table(s.volume)}")


def load_bronze(spark: Any, s: DatabricksSettings, source_dir: str | None = None) -> dict:
    """Load each CSV file as a bronze table, every column as text, nothing changed."""
    folder = source_dir or s.volume_path
    counts = {}
    for name in BRONZE:
        df = (
            spark.read.option("header", True)
            .option("escape", '"')
            .option("multiLine", True)
            .csv(f"{folder}/{name}.csv")
        )
        _write(df, s.table(f"bronze_{name}"))
        counts[name] = df.count()
    return counts


# ---------------------------------------------------------------- silver


def build_silver(spark: Any, s: DatabricksSettings) -> dict:
    b, t = (lambda n: s.table(f"bronze_{n}")), (lambda n: s.table(f"silver_{n}"))
    _write(spark.sql(f"""
        SELECT DISTINCT
          txn_id,
          txn_type,
          CAST(booked_at AS TIMESTAMP_NTZ)   AS booked_at,
          CAST(amount_eur AS DOUBLE)     AS amount_eur,
          vendor_id,
          vendor_name,
          vendor_country,
          invoice_no,
          requester_id,
          approver_id,
          CAST(approved_at AS TIMESTAMP_NTZ) AS approved_at,
          expense_category,
          CAST(nights AS INT)            AS nights,
          description
        FROM {b('transactions')}
        WHERE txn_id IS NOT NULL
    """), t("transactions"))
    _write(spark.sql(f"""
        SELECT
          vendor_id,
          name,
          country,
          category,
          concat('****', right(iban, 4)) AS iban_masked,
          CAST(onboarded_on AS DATE)     AS onboarded_on
        FROM {b('vendors')}
        WHERE vendor_id IS NOT NULL
    """), t("vendors"))
    _write(spark.sql(f"""
        SELECT
          employee_id,
          name,
          department,
          role,
          manager_id,
          CAST(approval_limit_eur AS DOUBLE) AS approval_limit_eur
        FROM {b('employees')}
        WHERE employee_id IS NOT NULL
    """), t("employees"))
    return {n: spark.table(t(n)).count() for n in ("transactions", "vendors", "employees")}


# ---------------------------------------------------------------- gold: rules


def rule_queries(s: DatabricksSettings) -> dict[str, str]:
    """One Spark SQL query per rule that needs no sequential logic."""
    tx, vendors = s.table("silver_transactions"), s.table("silver_vendors")
    start, end = config.BUSINESS_HOURS
    countries = ", ".join(f"'{c}'" for c in sorted(config.HIGH_RISK_COUNTRIES))
    units = {"hotel": "per night", "taxi": "per ride"}
    caps = ", ".join(
        f"('{cat}', {cap}, '{config.EXPENSE_CAP_CLAUSES[cat]}', '{units.get(cat, 'per claim')}')"
        for cat, cap in config.EXPENSE_CAPS.items()
    )
    return {
        "duplicate_payment": f"""
            WITH inv AS (
              SELECT *,
                LAG(txn_id)     OVER w AS prev_id,
                LAG(booked_at)  OVER w AS prev_at,
                LAG(invoice_no) OVER w AS prev_no
              FROM {tx}
              WHERE txn_type = 'invoice' AND vendor_id IS NOT NULL
              WINDOW w AS (PARTITION BY vendor_id, amount_eur ORDER BY booked_at, txn_id)
            )
            SELECT
              'duplicate_payment' AS rule,
              array(prev_id, txn_id) AS txn_ids,
              '{config.CLAUSES['duplicate_payment']}' AS clause,
              CASE WHEN invoice_no = prev_no THEN 'high' ELSE 'medium' END AS severity,
              concat(vendor_id, ' paid ', {_eur('amount_eur')}, ' twice, ',
                     CAST(FLOOR((unix_timestamp(booked_at) - unix_timestamp(prev_at)) / 86400)
                          AS INT),
                     ' days apart (',
                     CASE WHEN invoice_no = prev_no
                          THEN concat('same invoice number ', invoice_no)
                          ELSE 'different numbers' END,
                     ')') AS reason
            FROM inv
            WHERE prev_id IS NOT NULL
              AND booked_at <= prev_at + INTERVAL {config.DUPLICATE_WINDOW_DAYS} DAYS
        """,
        "unknown_vendor": f"""
            SELECT
              'unknown_vendor' AS rule,
              array(t.txn_id) AS txn_ids,
              '{config.CLAUSES['unknown_vendor']}' AS clause,
              'high' AS severity,
              concat('payment of ', {_eur('t.amount_eur')}, ' to ', coalesce(t.vendor_id, '?'),
                     ' (', coalesce(t.vendor_name, '?'), '), ',
                     'which is not in the vendor master data') AS reason
            FROM {tx} t
            LEFT ANTI JOIN {vendors} v ON t.vendor_id = v.vendor_id
            WHERE t.txn_type = 'invoice'
        """,
        "self_approval": f"""
            SELECT
              'self_approval' AS rule,
              array(txn_id) AS txn_ids,
              '{config.CLAUSES['self_approval']}' AS clause,
              'high' AS severity,
              concat('segregation of duties: ', requester_id, ' requested a payment of ',
                     {_eur('amount_eur')}, ' (', txn_type, ') and approved it themselves',
                     CASE WHEN dayofweek(approved_at) IN (1, 7)
                            OR hour(approved_at) < {start} OR hour(approved_at) >= {end}
                          THEN concat(', approved outside business hours (',
                                      date_format(approved_at, 'EEE HH:mm'), ')')
                          ELSE '' END) AS reason
            FROM {tx}
            WHERE requester_id = approver_id
        """,
        "round_amount_high_risk": f"""
            SELECT
              'round_amount_high_risk' AS rule,
              array(txn_id) AS txn_ids,
              '{config.CLAUSES['round_amount_high_risk']}' AS clause,
              'high' AS severity,
              concat('round sum of ', {_eur('amount_eur')}, ' to ', vendor_id,
                     ' in high-risk jurisdiction ', vendor_country) AS reason
            FROM {tx}
            WHERE txn_type = 'invoice'
              AND vendor_country IN ({countries})
              AND amount_eur % {config.ROUND_AMOUNT_UNIT} = 0
        """,
        "expense_over_cap": f"""
            WITH claims AS (
              SELECT t.txn_id, t.requester_id, t.expense_category, c.cap, c.clause, c.unit,
                     try_divide(t.amount_eur,
                                CASE WHEN t.expense_category = 'hotel' AND t.nights IS NOT NULL
                                     THEN t.nights ELSE 1 END) AS per_unit
              FROM {tx} t
              JOIN (VALUES {caps}) AS c(category, cap, clause, unit)
                ON t.expense_category = c.category
              WHERE t.txn_type = 'expense'
            )
            SELECT
              'expense_over_cap' AS rule,
              array(txn_id) AS txn_ids,
              clause,
              CASE WHEN per_unit <= 1.5 * cap THEN 'medium' ELSE 'high' END AS severity,
              concat(expense_category, ' claim of ', {_eur('per_unit')}, ' ', unit, ' by ',
                     requester_id, ', cap is ', {_eur('cap')}) AS reason
            FROM claims
            WHERE per_unit > cap
        """,
    }


def split_invoice_flags(spark: Any, s: DatabricksSettings):
    """Spark SQL picks the invoices just below the approval limit; the local clustering
    function groups that small band on the driver."""
    limit = config.TEAM_LEAD_LIMIT
    band = spark.sql(f"""
        SELECT txn_id, txn_type, booked_at, amount_eur, vendor_id, invoice_no, requester_id
        FROM {s.table('silver_transactions')}
        WHERE txn_type = 'invoice'
          AND amount_eur >= {config.SPLIT_BAND_SHARE * limit} AND amount_eur < {limit}
    """).toPandas()
    if not band.empty:
        band["booked_at"] = pd.to_datetime(band["booked_at"])
    flags = split_invoices(band, pd.DataFrame()) if not band.empty else []
    rows = [(f.rule, list(f.txn_ids), f.clause, f.severity, f.reason) for f in flags]
    return spark.createDataFrame(rows, FLAG_SCHEMA)


def build_gold_flags(spark: Any, s: DatabricksSettings) -> dict:
    df = split_invoice_flags(spark, s)
    for sql in rule_queries(s).values():
        df = df.unionByName(spark.sql(sql))
    _write(df, s.table(GOLD_FLAGS))
    counts = spark.sql(
        f"SELECT rule, COUNT(*) AS n FROM {s.table(GOLD_FLAGS)} GROUP BY rule ORDER BY rule"
    ).collect()
    return {r["rule"]: r["n"] for r in counts}


# ---------------------------------------------------------------- gold: anomaly model


def build_anomaly_scores(
    spark: Any,
    s: DatabricksSettings,
    *,
    contamination: float = 0.01,
    seed: int = 0,
    log_mlflow: bool = True,
) -> dict:
    """Fit the Isolation Forest on the silver transactions, write ``gold_anomaly_scores``,
    and (with ``log_mlflow``) log the run and register the model in Unity Catalog."""
    tx = spark.table(s.table("silver_transactions")).toPandas()
    for col in ("booked_at", "approved_at"):
        tx[col] = pd.to_datetime(tx[col])
    tx = tx.sort_values("txn_id").reset_index(drop=True)
    model, X = fit_anomaly_model(tx, contamination=contamination, seed=seed)
    scores = score_frame(tx, model, X)
    _write(spark.createDataFrame(scores), s.table(GOLD_SCORES))
    summary = {"transactions": len(scores), "anomalies": int(scores.is_anomaly.sum())}

    if log_mlflow:
        import mlflow
        from mlflow.models import infer_signature

        mlflow.set_registry_uri("databricks-uc")
        with mlflow.start_run(run_name="audit_anomaly_isolation_forest") as run:
            mlflow.log_params({"n_estimators": model.n_estimators,
                               "contamination": contamination, "seed": seed,
                               "features": ",".join(X.columns)})
            mlflow.log_metrics(summary)
            mlflow.sklearn.log_model(
                model,
                "model",
                signature=infer_signature(X, model.predict(X)),
                input_example=X.head(5),
                registered_model_name=s.model_full_name,
            )
            summary["mlflow_run_id"] = run.info.run_id
    return summary


# ---------------------------------------------------------------- checks and full run


def check_ground_truth(spark: Any, s: DatabricksSettings) -> pd.DataFrame:
    """Planted cases per red flag and how many the gold rule flags caught."""
    return spark.sql(f"""
        WITH flagged AS (
          SELECT rule, explode(txn_ids) AS txn_id FROM {s.table(GOLD_FLAGS)}
        )
        SELECT g.red_flag,
               COUNT(DISTINCT g.case_id) AS planted,
               COUNT(DISTINCT CASE WHEN f.txn_id IS NOT NULL THEN g.case_id END) AS caught
        FROM {s.table('bronze_ground_truth')} g
        LEFT JOIN flagged f ON g.txn_id = f.txn_id AND g.red_flag = f.rule
        GROUP BY g.red_flag
        ORDER BY g.red_flag
    """).toPandas()


def run_pipeline(
    spark: Any,
    s: DatabricksSettings,
    *,
    source_dir: str | None = None,
    contamination: float = 0.01,
    log_mlflow: bool = True,
) -> dict:
    return {
        "bronze": load_bronze(spark, s, source_dir),
        "silver": build_silver(spark, s),
        "gold_flags": build_gold_flags(spark, s),
        "gold_anomaly_scores": build_anomaly_scores(
            spark, s, contamination=contamination, log_mlflow=log_mlflow
        ),
    }
