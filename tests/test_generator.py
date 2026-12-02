import pandas as pd

from audit_copilot import config
from audit_copilot.data import generate, load_sqlite, save_sqlite


def test_same_seed_same_data():
    a = generate(seed=3, n_invoices=200, n_expenses=100)
    b = generate(seed=3, n_invoices=200, n_expenses=100)
    pd.testing.assert_frame_equal(a.transactions, b.transactions)
    pd.testing.assert_frame_equal(a.ground_truth, b.ground_truth)


def test_every_red_flag_is_planted(dataset):
    counts = dataset.ground_truth.groupby("red_flag").case_id.nunique()
    assert set(counts.index) == set(config.RED_FLAGS)
    assert (counts == 3).all()


def test_ground_truth_points_at_real_transactions(dataset):
    assert set(dataset.ground_truth.txn_id) <= set(dataset.transactions.txn_id)
    assert dataset.transactions.txn_id.is_unique


def test_normal_transactions_follow_the_rules(dataset):
    tx = dataset.transactions
    planted = set(dataset.ground_truth.txn_id)
    normal = tx[~tx.txn_id.isin(planted)]
    assert (normal.requester_id != normal.approver_id).all()
    assert normal.vendor_id.dropna().isin(dataset.vendors.vendor_id).all()
    assert (normal.approved_at >= normal.booked_at).all()


def test_approver_limit_covers_amount(dataset):
    tx = dataset.transactions
    planted = set(dataset.ground_truth.txn_id)
    emp = dataset.employees.set_index("employee_id")
    for r in tx[~tx.txn_id.isin(planted)].itertuples():
        assert r.amount_eur <= config.APPROVAL_LIMITS[emp.loc[r.approver_id, "role"]]


def test_sqlite_round_trip(dataset, tmp_path):
    db = save_sqlite(dataset, tmp_path / "audit.db")
    back = load_sqlite(db)
    pd.testing.assert_frame_equal(
        back.transactions, dataset.transactions, check_dtype=False, check_exact=False
    )
    pd.testing.assert_frame_equal(back.ground_truth, dataset.ground_truth, check_dtype=False)
