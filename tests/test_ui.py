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
