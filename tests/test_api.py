"""The API end to end: audits, reviews, reports and the decision log."""

import sqlite3

import pytest
from fastapi.testclient import TestClient

from audit_copilot.agents.schemas import Citation, Finding
from audit_copilot.api import create_app
from audit_copilot.data import generate, save_sqlite
from audit_copilot.llm.fake import FakeLLM, ScriptedLLM
from audit_copilot.service import AuditService

REVIEWER = "A. Sharma"


@pytest.fixture(scope="module")
def data_db(tmp_path_factory):
    ds = generate(seed=5, n_invoices=300, n_expenses=200)
    return save_sqlite(ds, tmp_path_factory.mktemp("data") / "audit.db")


@pytest.fixture()
def make_client(data_db, tmp_path, index):
    def make(llm=None, state=None):
        svc = AuditService(data_db, state or tmp_path / "state", llm or FakeLLM(), index)
        return TestClient(create_app(svc)), svc
    return make


def _start(client, **body):
    r = client.post("/audits", json=body)
    assert r.status_code == 202
    run_id = r.json()["run_id"]
    audit = client.get(f"/audits/{run_id}").json()  # background task has run by now
    return run_id, audit


def _approve_all(client, run_id):
    for rv in client.get("/reviews", params={"run_id": run_id}).json():
        r = client.post(f"/reviews/{rv['review_id']}",
                        json={"decision": "approve", "reviewer": REVIEWER})
        assert r.status_code == 200, r.text


def test_health(make_client):
    client, _ = make_client()
    assert client.get("/health").json()["policy_clauses"] == 34


def test_audit_pauses_and_report_waits_for_reviews(make_client):
    client, _ = make_client()
    run_id, audit = _start(client, limit=6)
    assert audit["status"] == "awaiting_review"
    assert audit["cases_total"] == 6 == audit["cases_done"]
    reviews = client.get("/reviews").json()
    assert len(reviews) == 6 and all(r["review_id"].startswith(run_id) for r in reviews)

    blocked = client.get(f"/audits/{run_id}/report")
    assert blocked.status_code == 409
    draft = client.get(f"/audits/{run_id}/report", params={"draft": True})
    assert draft.status_code == 200 and "**DRAFT.**" in draft.text

    _approve_all(client, run_id)
    assert client.get(f"/audits/{run_id}").json()["status"] == "completed"
    md = client.get(f"/audits/{run_id}/report").text
    assert "DRAFT" not in md and "approved by reviewer" in md
    pdf = client.get(f"/audits/{run_id}/report", params={"format": "pdf"})
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.content.startswith(b"%PDF")
    data = client.get(f"/audits/{run_id}/report", params={"format": "json"}).json()
    assert data["summary"]["reviewed"]["approved"] == 6


def test_reject_and_edit(make_client):
    client, _ = make_client()
    run_id, _ = _start(client, rules_only=True, limit=3)
    first, second, third = client.get("/reviews").json()

    r = client.post(f"/reviews/{first['review_id']}",
                    json={"decision": "reject", "reviewer": REVIEWER,
                          "comment": "contract on file"})
    assert r.json()["status"] == "rejected"

    finding = client.get(f"/reviews/{second['review_id']}").json()["state"]["finding"]
    finding["risk_level"] = "medium"
    r = client.post(f"/reviews/{second['review_id']}",
                    json={"decision": "edit", "reviewer": REVIEWER, "finding": finding})
    assert r.status_code == 200 and r.json()["risk_level"] == "medium"

    bad = dict(finding, case_id=third["case_id"])
    bad["citations"] = bad["citations"] + [{"kind": "clause", "ref": "PAY-8.8"}]
    r = client.post(f"/reviews/{third['review_id']}",
                    json={"decision": "edit", "reviewer": REVIEWER, "finding": bad})
    assert r.status_code == 422 and any("PAY-8.8" in p for p in r.json()["problems"])

    again = client.post(f"/reviews/{first['review_id']}",
                        json={"decision": "approve", "reviewer": REVIEWER})
    assert again.status_code == 409

    _approve_all(client, run_id)
    md = client.get(f"/audits/{run_id}/report").text
    assert "contract on file" in md and "edited by reviewer" in md


def test_guardrail_failure_cannot_be_approved(make_client, data_db, cases):
    def invented(req):
        from audit_copilot.llm.base import ChatResponse

        case = req.context["case"]
        return ChatResponse(parsed=Finding(
            case_id=case["case_id"], is_finding=True, red_flag="x", title="t",
            risk_level="medium", confidence=0.9, rationale="Breaks PAY-9.9.",
            citations=[Citation(kind="clause", ref="PAY-9.9"),
                       Citation(kind="transaction", ref=case["txn_ids"][0])],
        ))

    client, _ = make_client(ScriptedLLM({"assessor": [invented, invented]}))
    run_id, _ = _start(client, rules_only=True, limit=1)
    [rv] = client.get("/reviews").json()
    assert rv["review_reasons"][0].startswith("guardrail rejected")
    r = client.post(f"/reviews/{rv['review_id']}",
                    json={"decision": "approve", "reviewer": REVIEWER})
    assert r.status_code == 409


def test_unknown_ids(make_client):
    client, _ = make_client()
    assert client.get("/audits/AUD-nope").status_code == 404
    assert client.get("/reviews/AUD-nope:CASE-001").status_code == 404
    assert client.get("/reviews/garbage").status_code == 404
    assert client.get("/audits/AUD-nope/report").status_code == 404


def test_paused_case_survives_a_restart(make_client, tmp_path):
    state = tmp_path / "shared"
    client, _ = make_client(state=state)
    run_id, _ = _start(client, rules_only=True, limit=2)
    review_id = client.get("/reviews").json()[0]["review_id"]

    restarted, _ = make_client(state=state)  # new service, same state folder
    r = restarted.post(f"/reviews/{review_id}",
                       json={"decision": "approve", "reviewer": REVIEWER})
    assert r.status_code == 200 and r.json()["status"] == "approved"


def test_one_failing_case_does_not_stop_the_audit(make_client):
    client, _ = make_client(ScriptedLLM({"supervisor": [RuntimeError("model timed out")]}))
    run_id, audit = _start(client, rules_only=True, limit=3)
    assert audit["case_status"].get("failed") == 1
    assert audit["case_status"].get("awaiting_review") == 2
    _approve_all(client, run_id)
    md = client.get(f"/audits/{run_id}/report").text
    assert "investigation failed" in md and "model timed out" in md


def test_decision_log_records_everything_and_detects_tampering(make_client, tmp_path):
    client, svc = make_client()
    run_id, _ = _start(client, rules_only=True, limit=2)
    _approve_all(client, run_id)
    log = client.get(f"/audits/{run_id}/log").json()
    assert log["integrity"]["ok"]
    actions = {e["action"] for e in log["entries"]}
    assert {"audit_started", "screening_done", "llm_call", "investigator", "guardrails",
            "review_requested", "human_review", "finalize"} <= actions
    reviewer = [e for e in log["entries"] if e["action"] == "human_review"]
    assert reviewer and all(e["actor"] == f"reviewer:{REVIEWER}" for e in reviewer)
    calls = [e for e in log["entries"] if e["action"] == "llm_call"]
    assert all("system" in e["details"] and "response" in e["details"] for e in calls)

    victim = log["entries"][5]["seq"]
    con = sqlite3.connect(svc.state_dir / "decision_log.db")
    con.execute("UPDATE decision_log SET details = '{}' WHERE seq = ?", (victim,))
    con.commit()
    con.close()
    broken = client.get(f"/audits/{run_id}/log").json()["integrity"]
    assert broken == {"ok": False, "entries": broken["entries"], "broken_at": victim}
