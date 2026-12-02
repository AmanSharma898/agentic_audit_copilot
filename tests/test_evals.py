import json

import pytest

from audit_copilot.agents.schemas import PolicyMatch
from audit_copilot.cli import main
from audit_copilot.evals import (
    EvalConfig,
    check,
    make_baseline,
    run_eval,
    write_jsonl,
    write_markdown,
)
from audit_copilot.llm.fake import FakeLLM, ScriptedLLM

SMALL = dict(seeds=[3], n_invoices=400, n_expenses=250)


@pytest.fixture(scope="module")
def result(index):
    return run_eval(FakeLLM(), index, EvalConfig(**SMALL))


def test_metrics_on_the_fake_model(result):
    m = result.seeds[0].metrics
    for key in ("screening_recall", "correct_policy", "red_flag_accuracy", "planted_confirmed",
                "citation_validity", "review_routing"):
        assert m[key] == 1.0, key
    assert m["planted_cases"] == 18
    assert m["tokens_per_audit"] > 0 and m["seconds_per_audit"] > 0
    assert m["cost_eur_per_audit"] is None  # no prices given


def test_baseline_round_trip_passes(result):
    baseline = make_baseline(result)
    assert len(baseline["expected_findings"]["3"]) == 18
    gate = check(result, baseline)
    assert gate.passed, gate.failures


def test_wrong_clause_fails_the_gate(index, result):
    baseline = make_baseline(result)
    wrong = PolicyMatch(clause_ids=["PAY-6.1"], rationale="records clause")
    bad = run_eval(ScriptedLLM({"policy": [wrong]}), index,
                   EvalConfig(**SMALL, include_anomalies=False))
    gate = check(bad, baseline)
    assert not gate.passed
    assert any("expected" in f and "PAY-6.1" in f for f in gate.failures)
    assert any("correct_policy" in f for f in gate.failures)


def test_false_alarms_and_token_growth_are_caught(result):
    baseline = make_baseline(result)
    baseline["thresholds"]["false_alarm_rate"] = {"max": -0.01}  # impossible: forces failure
    baseline["tokens_per_audit"]["3"] = 1
    gate = check(result, baseline)
    assert any("false_alarm_rate" in f for f in gate.failures)
    assert any("tokens" in w for w in gate.warnings)


def test_cost_estimate_uses_prompt_and_answer_prices(index):
    r = run_eval(FakeLLM(), index, EvalConfig(**SMALL, include_anomalies=False,
                                              price_in_eur_per_1m=1.0, price_out_eur_per_1m=1.0))
    m = r.seeds[0].metrics
    assert m["cost_eur_per_audit"] == pytest.approx(m["tokens_per_audit"] / 1e6, abs=1e-4)


def test_exports(result, tmp_path):
    n = write_jsonl(result, tmp_path / "cases.jsonl")
    lines = [json.loads(x) for x in (tmp_path / "cases.jsonl").read_text().splitlines()]
    assert n == len(lines) == result.seeds[0].metrics["cases"]
    first = lines[0]
    assert {"id", "input", "actual_output", "expected_output", "retrieval_context",
            "scores", "metadata"} <= set(first)
    planted = [x for x in lines if x["metadata"]["planted_case"]]
    assert all(x["expected_output"]["clause"] for x in planted)
    md = write_markdown(result, check(result, make_baseline(result)), tmp_path / "r.md")
    assert "Regression gate: PASSED" in md and "| Correct policy |" in md


def test_cli_eval_gate(tmp_path):
    base = tmp_path / "baseline.json"
    args = ["eval", "--seeds", "3", "--invoices", "400", "--expenses", "250", "--rules-only",
            "--baseline", str(base), "--out", str(tmp_path / "out")]
    assert main([*args, "--update-baseline"]) == 0
    assert main(args) == 0
    data = json.loads(base.read_text())
    data["expected_findings"]["3"][0]["clause"] = "TE-5.1"  # pretend the baseline expects this
    base.write_text(json.dumps(data))
    assert main(args) == 1
    report = (tmp_path / "out" / "eval_report.md").read_text()
    assert "FAILED" in report and "TE-5.1" in report
