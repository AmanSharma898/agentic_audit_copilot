import pytest

from audit_copilot.cli import main
from audit_copilot.data import generate
from audit_copilot.screening import evaluate, screen


def test_screening_finds_every_planted_case(dataset):
    result = screen(dataset.transactions, dataset.vendors)
    metrics = evaluate(result, dataset.ground_truth)
    assert metrics["recall"] == 1.0, metrics["missed_cases"]
    assert metrics["rule_precision"] > 0.8


@pytest.mark.parametrize("seed", [1, 42, 2026])
def test_recall_holds_across_seeds(seed):
    ds = generate(seed=seed, n_invoices=800, n_expenses=500)
    metrics = evaluate(screen(ds.transactions, ds.vendors), ds.ground_truth)
    assert metrics["recall"] == 1.0, metrics["missed_cases"]


def test_every_rule_flag_cites_a_clause(dataset):
    result = screen(dataset.transactions, dataset.vendors)
    assert result.flags
    assert all(f.clause for f in result.flags)


def test_anomaly_scores_cover_every_transaction(dataset):
    result = screen(dataset.transactions, dataset.vendors)
    assert len(result.scores) == len(dataset.transactions)
    assert result.scores.anomaly_score.notna().all()


def test_cli_end_to_end(tmp_path):
    data = tmp_path / "data"
    assert main(["generate", "--out", str(data), "--invoices", "300", "--expenses", "200"]) == 0
    assert (data / "audit.db").exists()
    rc = main(["screen", "--db", str(data / "audit.db"), "--evaluate", "--min-recall", "1.0"])
    assert rc == 0
    assert (data / "screening" / "candidates.csv").exists()
    assert (data / "screening" / "metrics.json").exists()
