import json

import pytest

from audit_copilot.llm.base import ToolCall
from audit_copilot.tools import ToolBox, policy_tools
from audit_copilot.tools.sql import MAX_ROWS


def test_query_transactions_filters_and_caps(store):
    vendor = store.query_transactions(txn_type="invoice", limit=1)["transactions"][0]["vendor_id"]
    res = store.query_transactions(vendor_id=vendor, limit=500)
    assert res["returned"] <= MAX_ROWS
    assert all(r["vendor_id"] == vendor for r in res["transactions"])
    assert res["total_matching"] >= res["returned"]


def test_query_transactions_needs_a_filter(store):
    with pytest.raises(ValueError):
        store.query_transactions()


def test_unknown_vendor_is_reported(store, dataset):
    planted = dataset.ground_truth.query("red_flag == 'unknown_vendor'").txn_id.iloc[0]
    vendor = store.get_transactions([planted])[0]["vendor_id"]
    assert store.get_vendor(vendor)["in_master_data"] is False


def test_employee_counts_self_approvals(store, dataset):
    planted = dataset.ground_truth.query("red_flag == 'self_approval'").txn_id.iloc[0]
    emp = store.get_transactions([planted])[0]["requester_id"]
    assert store.get_employee(emp)["self_approved_count"] >= 1


def test_toolbox_masks_results_and_handles_errors(store):
    box = ToolBox(store.tools())
    out = json.loads(box.run(ToolCall("1", "get_vendor", {"vendor_id": "V001"})))
    assert out["iban"] == "[IBAN masked]"
    emp = json.loads(box.run(ToolCall("2", "get_employee", {"employee_id": "E001"})))
    assert emp["name"] == "[name masked]"
    assert "error" in json.loads(box.run(ToolCall("3", "drop_tables", {})))
    assert "error" in json.loads(box.run(ToolCall("4", "get_vendor", {"wrong": 1})))
    assert "error" in json.loads(box.run(ToolCall("5", "query_transactions", {})))


def test_policy_tools(index):
    box = ToolBox(policy_tools(index))
    hits = json.loads(box.run(ToolCall("1", "search_policies", {"query": "hotel per night"})))
    assert hits[0]["clause_id"] == "TE-3.2"
    assert json.loads(box.run(ToolCall("2", "get_clause", {"clause_id": "PAY-9.9"})))[
        "found"] is False


def test_cases_group_flags_by_shared_transactions(cases, dataset):
    planted = dataset.ground_truth.groupby("case_id").txn_id.apply(set)
    rule_cases = [c for c in cases if c.rules != ["anomaly"]]
    assert len(rule_cases) == len(planted)
    for txns in planted:
        assert sum(bool(txns & set(c.txn_ids)) for c in rule_cases) == 1
    assert [c.case_id for c in cases] == [f"CASE-{i:03d}" for i in range(1, len(cases) + 1)]
