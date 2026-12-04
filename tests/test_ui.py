"""The Streamlit UI, driven headlessly with Streamlit's AppTest."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "src" / "audit_copilot" / "ui" / "app.py")


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIT_DB", str(tmp_path / "data" / "audit.db"))
    monkeypatch.setenv("AUDIT_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("AUDIT_EVAL_DIR", str(tmp_path / "eval"))
    monkeypatch.setenv("AUDIT_BASELINE", str(ROOT / "evals" / "baseline.json"))
    monkeypatch.setenv("AUDIT_POLICY_DIR", str(ROOT / "policies"))
    monkeypatch.setenv("AUDIT_LLM", "fake")
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    at.button(key="first_generate").click().run()
    assert not at.exception
    return at


def go(at, page):
    at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def start_audit(at, rules_only=True, limit=4):
    go(at, "Run audit")
    at.checkbox(key="rules_only").check()
    at.number_input(key="limit").set_value(limit)
    at.button(key="start_audit").click().run()
    assert not at.exception
    return at


def test_first_run_generates_data_and_every_page_renders(app):
    assert app.header[0].value == "Overview"
    assert [m.label for m in app.metric][:3] == ["Transactions", "Volume", "Flagged by screening"]
    for page in ("Run audit", "Review queue", "Findings & report", "Decision log", "Evaluation"):
        go(app, page)


def test_audit_then_review_in_the_ui(app):
    start_audit(app)
    assert "4 waiting for your review" in app.success[0].value
    go(app, "Review queue")
    rid = app.selectbox(key="review_choice").value

    app.button(key="submit_review").click().run()  # no name yet
    assert "Enter your name" in app.error[0].value

    app.text_input(key="reviewer").input("A. Sharma")
    app.radio(key=f"decision_{rid}").set_value("reject")
    app.text_area(key=f"comment_{rid}").input("contract on file")
    app.button(key="submit_review").click().run()
    assert not app.exception
    assert "rejected by reviewer" in app.success[0].value

    rid2 = app.selectbox(key="review_choice").value
    assert rid2 != rid
    app.radio(key=f"decision_{rid2}").set_value("edit").run()
    app.selectbox(key=f"e_risk_{rid2}").set_value("medium")
    app.button(key="submit_review").click().run()
    assert "edited by reviewer" in app.success[0].value


def test_report_page_offers_a_draft_then_the_final_report(app):
    start_audit(app, limit=2)
    go(app, "Findings & report")
    assert "still wait for review" in app.info[0].value
    app.toggle(key="draft").set_value(True).run()
    assert not app.exception
    assert len(app.get("download_button")) == 2

    go(app, "Review queue")
    app.text_input(key="reviewer").input("A. Sharma")
    for _ in range(2):
        app.button(key="submit_review").click().run()
    assert any("Nothing is waiting" in m.value for m in app.success)
    go(app, "Findings & report")
    assert not app.info  # no draft notice: the final report is available
    assert len(app.get("download_button")) == 2


def test_decision_log_and_evaluation_pages(app):
    start_audit(app, limit=1)
    go(app, "Decision log")
    assert "Integrity check passed" in app.success[0].value
    go(app, "Evaluation")
    app.text_input(key="eval_seeds").input("5")
    app.button(key="run_eval").click().run()
    assert not app.exception
    assert any("Regression gate passed" in s.value or "seed 5" in s.value for s in app.success) \
        or app.warning  # seed 5 is not in the baseline, so it is checked on thresholds only
    assert [m.label for m in app.metric][0] == "Screening recall"


@pytest.fixture()
def demo(tmp_path, monkeypatch):
    for key, value in {
        "AUDIT_DB": tmp_path / "data" / "audit.db", "AUDIT_STATE_DIR": tmp_path / "state",
        "AUDIT_EVAL_DIR": tmp_path / "eval", "AUDIT_BASELINE": ROOT / "evals" / "baseline.json",
        "AUDIT_POLICY_DIR": ROOT / "policies", "AUDIT_LLM": "fake", "AUDIT_DEMO": "1",
    }.items():
        monkeypatch.setenv(key, str(value))
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_demo_mode_sets_itself_up_with_an_audit_waiting(demo):
    assert demo.header[0].value == "Overview"
    assert "Demo" in demo.sidebar.info[0].value
    assert "offline demo model" in demo.sidebar.info[0].value
    go(demo, "Review queue")
    assert "wait for an auditor" in demo.markdown[0].value or demo.dataframe


def test_demo_shortcut_then_reset(demo):
    go(demo, "Review queue")
    demo.text_input(key="reviewer").input("A. Sharma")
    demo.button(key="bulk_approve").click().run()
    assert not demo.exception
    assert any("still open" in m.value for m in demo.success)
    assert demo.dataframe[0].value.shape[0] == 1  # only the open case is left

    demo.sidebar.button(key="reset_demo").click().run()
    assert not demo.exception
    go(demo, "Review queue")
    assert demo.dataframe[0].value.shape[0] > 1  # a fresh audit, every case open again


@pytest.fixture()
def databricks_ui(tmp_path, monkeypatch):
    """The UI with the Databricks source switched on. The SQL warehouse is replaced by the
    local file, so the test checks the UI wiring, not the connection."""
    import audit_copilot.databricks.source as dbsource
    from audit_copilot.data import generate, save_sqlite
    from audit_copilot.data.source import LocalSource

    db = tmp_path / "remote.db"
    save_sqlite(generate(42, n_invoices=400, n_expenses=200), db)

    class FakeDatabricksSource(LocalSource):
        def __init__(self):
            super().__init__(db)

        def describe(self):
            return "databricks:workspace.audit"

    monkeypatch.setattr(dbsource, "DatabricksSource", FakeDatabricksSource)
    for key, value in {
        "AUDIT_DB": tmp_path / "data" / "audit.db", "AUDIT_STATE_DIR": tmp_path / "state",
        "AUDIT_POLICY_DIR": ROOT / "policies", "AUDIT_LLM": "fake",
        "AUDIT_SOURCE": "databricks", "DATABRICKS_HOST": "dbc-test.cloud.databricks.com",
        "DATABRICKS_HTTP_PATH": "/sql/1.0/warehouses/test", "DATABRICKS_TOKEN": "test",
    }.items():
        monkeypatch.setenv(key, str(value))
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_databricks_source_needs_no_local_file_and_says_where_data_comes_from(databricks_ui):
    at = databricks_ui
    assert at.header[0].value == "Overview"
    assert at.sidebar.radio(key="source").value == "databricks"
    assert any("Data from Databricks" in i.value for i in at.info)
    assert "workspace.audit" in at.sidebar.caption[0].value
    go(at, "Run audit")
    assert at.button(key="reread_databricks")
    assert not [b for b in at.button if b.key == "generate"]  # data lives in Databricks


def test_awaiting_review_is_explained_and_links_to_the_queue(databricks_ui):
    at = start_audit(databricks_ui, limit=3)
    go(at, "Overview")
    assert [m for m in at.metric if m.label == "Awaiting review"][0].help
    assert any("not an error" in m.value for m in at.markdown)
    at.button(key="overview_to_review").click().run()
    assert not at.exception
    assert at.header[0].value == "Review queue"


def test_switching_back_to_local_keeps_audits_apart(databricks_ui, tmp_path):
    at = start_audit(databricks_ui, limit=2)
    at.sidebar.radio(key="source").set_value("local").run()
    assert not at.exception
    assert at.button(key="first_generate")  # no local data yet: the local first-run screen
