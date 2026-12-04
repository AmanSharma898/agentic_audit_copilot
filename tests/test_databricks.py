"""The Databricks pipeline must give the same results as the local pipeline.

The Spark tests run the real medallion code (bronze -> silver -> gold) in a local Spark
session with ANSI SQL on, as on Databricks, and compare every flag, score and agent tool
answer with the local SQLite/pandas version. They need ``pip install -e ".[spark]"`` and
Java; without PySpark they are skipped.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import numpy as np
import pytest

from audit_copilot.data import generate, save_csv
from audit_copilot.data.backends import DatabricksSqlBackend, normalize
from audit_copilot.databricks.settings import DatabricksSettings
from audit_copilot.tools.sql import TransactionStore

# ------------------------------------------------------------------ without Spark


def test_normalize_matches_sqlite_types():
    assert normalize(dt.datetime(2026, 1, 2, 9, 11)) == "2026-01-02T09:11:00"
    assert normalize(dt.date(2026, 1, 2)) == "2026-01-02"
    assert normalize(Decimal("12.50")) == 12.5
    assert normalize(np.array(["T1", "T2"])) == ["T1", "T2"]
    assert normalize(np.float64(1.5)) == 1.5


def test_settings_names_and_validation():
    s = DatabricksSettings()
    assert s.table("gold_flags") == "workspace.audit.gold_flags"
    assert s.volume_path == "/Volumes/workspace/audit/raw"
    assert s.store_tables()["transactions"] == "workspace.audit.silver_transactions"
    with pytest.raises(ValueError):
        DatabricksSettings(schema="audit; DROP TABLE x")


def test_sql_warehouse_backend_with_fake_connection():
    class Cursor:
        description = [("txn_id",), ("booked_at",), ("amount_eur",)]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params):
            self.sql, self.params = sql, params

        def fetchall(self):
            return [("T00001", dt.datetime(2026, 1, 2, 9, 11), Decimal("1251.45"))]

    class Connection:
        def cursor(self):
            return Cursor()

    backend = DatabricksSqlBackend(connection=Connection())
    assert backend.rows("SELECT 1", {"v": "V001"}) == [
        {"txn_id": "T00001", "booked_at": "2026-01-02T09:11:00", "amount_eur": 1251.45}
    ]


def test_databricks_backend_needs_settings(monkeypatch):
    for var in ("DATABRICKS_HOST", "DATABRICKS_HTTP_PATH", "DATABRICKS_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(RuntimeError, match="DATABRICKS_HOST"):
        DatabricksSqlBackend()


def test_upload_puts_every_csv_into_the_volume(tmp_path):
    pytest.importorskip("databricks.sdk")
    from audit_copilot.databricks.upload import upload_dataset

    save_csv(generate(seed=3, n_invoices=50, n_expenses=30), tmp_path)

    class Recorder:
        def __init__(self):
            self.calls = []

        def create(self, **kw):
            self.calls.append(kw)

        def upload(self, path, fh, overwrite=False):
            self.calls.append((path, len(fh.read()) > 0, overwrite))

    class Client:
        schemas, volumes, files = Recorder(), Recorder(), Recorder()

    client = Client()
    paths = upload_dataset(tmp_path, DatabricksSettings(), client=client)
    assert paths == [f"/Volumes/workspace/audit/raw/{n}.csv"
                     for n in ("employees", "vendors", "transactions", "ground_truth")]
    assert all(ok and overwrite for _, ok, overwrite in client.files.calls)
    assert client.volumes.calls[0]["name"] == "raw"


# ------------------------------------------------------------------ local Spark

pyspark = pytest.importorskip("pyspark")


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    from pyspark.sql import SparkSession

    warehouse = tmp_path_factory.mktemp("warehouse")
    session = (
        SparkSession.builder.master("local[2]")
        .appName("audit-copilot-tests")
        .config("spark.sql.warehouse.dir", str(warehouse))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.ansi.enabled", "true")  # as on Databricks
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


@pytest.fixture(scope="module")
def ds():
    return generate(seed=42)


@pytest.fixture(scope="module")
def settings():
    return DatabricksSettings(catalog="spark_catalog", schema="audit_test")


@pytest.fixture(scope="module")
def pipeline(spark, ds, settings, tmp_path_factory):
    from audit_copilot.databricks.medallion import create_schema, run_pipeline

    raw = tmp_path_factory.mktemp("raw")
    save_csv(ds, raw)
    create_schema(spark, settings, with_volume=False)
    return run_pipeline(spark, settings, source_dir=str(raw), log_mlflow=False)


def _key(flag):
    return (flag.rule, tuple(flag.txn_ids), flag.clause, flag.severity, flag.reason)


def test_pipeline_layers(pipeline, ds):
    assert pipeline["bronze"]["transactions"] == len(ds.transactions)
    assert pipeline["silver"]["transactions"] == len(ds.transactions)
    assert pipeline["silver"]["vendors"] == len(ds.vendors)


def test_gold_flags_match_local_rules(spark, pipeline, ds, settings):
    from audit_copilot.data.backends import SparkBackend
    from audit_copilot.databricks.source import DatabricksSource
    from audit_copilot.screening import run_rules

    local = sorted(_key(f) for f in run_rules(ds.transactions, ds.vendors))
    source = DatabricksSource(settings, SparkBackend(spark))
    remote = sorted(_key(f) for f in source.screening().flags)
    assert remote == local


def test_gold_anomaly_scores_match_local_model(spark, pipeline, ds, settings):
    from audit_copilot.databricks.settings import GOLD_SCORES
    from audit_copilot.screening.anomaly import anomaly_scores

    local = anomaly_scores(ds.transactions).sort_values("txn_id").reset_index(drop=True)
    remote = (
        spark.table(settings.table(GOLD_SCORES)).toPandas()
        .sort_values("txn_id").reset_index(drop=True)
    )
    assert list(remote.txn_id) == list(local.txn_id)
    assert set(remote[remote.is_anomaly].txn_id) == set(local[local.is_anomaly].txn_id)
    np.testing.assert_allclose(remote.anomaly_score, local.anomaly_score, rtol=1e-9)


def test_every_planted_rule_case_is_caught(spark, pipeline, settings):
    from audit_copilot.databricks.medallion import check_ground_truth

    gt = check_ground_truth(spark, settings)
    assert len(gt) == 6
    assert (gt.caught == gt.planted).all()


def test_ibans_do_not_reach_silver(spark, pipeline, settings):
    cols = spark.table(settings.table("silver_vendors")).columns
    assert "iban" not in cols
    masked = spark.table(settings.table("silver_vendors")).first()["iban_masked"]
    assert masked.startswith("****") and len(masked) == 8


def test_agent_tools_give_the_same_answers(spark, pipeline, ds, settings):
    local = TransactionStore.from_dataset(ds)
    remote = TransactionStore.spark(spark, settings)
    tx = ds.transactions
    vendor = tx[tx.txn_type == "invoice"].vendor_id.iloc[0]
    employee = tx.requester_id.iloc[0]
    ids = list(tx.txn_id.iloc[:5])

    assert remote.count_transactions() == local.count_transactions()
    assert remote.period() == local.period()
    assert remote.existing_txn_ids(ids + ["T99999"]) == set(ids)

    def same(a, b):
        assert normalize_nan(a) == normalize_nan(b)

    same(remote.get_transactions(ids), local.get_transactions(ids))
    same(remote.query_transactions(vendor_id=vendor, limit=50),
         local.query_transactions(vendor_id=vendor, limit=50))
    same(remote.query_transactions(requester_id=employee, date_from="2026-03-01",
                                   date_to="2026-06-30", min_amount=100),
         local.query_transactions(requester_id=employee, date_from="2026-03-01",
                                  date_to="2026-06-30", min_amount=100))
    same(remote.get_employee(employee), local.get_employee(employee))
    rv, lv = remote.get_vendor(vendor), local.get_vendor(vendor)
    assert rv.pop("iban_masked").startswith("****") and lv.pop("iban")
    same(rv, lv)
    assert remote.get_vendor("V999")["in_master_data"] is False


def normalize_nan(value):
    """SQLite gives NaN-free None; pandas-written floats can come back as x.0 ints."""
    if isinstance(value, dict):
        return {k: normalize_nan(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize_nan(v) for v in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def test_cases_from_databricks_match_local_cases(spark, pipeline, ds, settings):
    from audit_copilot.agents.cases import build_cases
    from audit_copilot.data.backends import SparkBackend
    from audit_copilot.databricks.source import DatabricksSource
    from audit_copilot.screening import screen

    local = build_cases(screen(ds.transactions, ds.vendors))
    remote = build_cases(DatabricksSource(settings, SparkBackend(spark)).screening())
    assert [(c.txn_ids, c.rules) for c in remote] == [(c.txn_ids, c.rules) for c in local]


def test_audit_runs_end_to_end_on_databricks_data(spark, pipeline, settings, index, tmp_path):
    from audit_copilot.data.backends import SparkBackend
    from audit_copilot.databricks.source import DatabricksSource
    from audit_copilot.llm.fake import FakeLLM
    from audit_copilot.service import AuditService

    source = DatabricksSource(settings, SparkBackend(spark))
    svc = AuditService(None, tmp_path / "state", FakeLLM(), index, source=source)
    audit = svc.start_audit(limit=4)
    assert audit["cases_total"] == 4
    assert audit["status"] != "failed"
    assert audit["screening"]["transactions"] == source.store.count_transactions()


def test_dashboard_tables_from_databricks_match_local(spark, pipeline, ds, settings):
    from audit_copilot.data.backends import SparkBackend
    from audit_copilot.databricks.source import DatabricksSource

    tx, vendors = DatabricksSource(settings, SparkBackend(spark)).tables()
    local = ds.transactions.sort_values("txn_id").reset_index(drop=True)
    assert list(tx.txn_id) == list(local.txn_id)
    assert str(tx.booked_at.dtype).startswith("datetime64")
    np.testing.assert_allclose(tx.amount_eur, local.amount_eur)
    assert (tx.booked_at.dt.to_period("M") == local.booked_at.dt.to_period("M")).all()
    assert len(vendors) == len(ds.vendors) and "iban" not in vendors.columns
