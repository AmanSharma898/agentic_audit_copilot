"""Each rule on small hand-made tables: one case it must flag, one it must not."""

import pandas as pd

from audit_copilot.screening import rules

VENDORS = pd.DataFrame({"vendor_id": ["V001", "V002", "V061"], "country": ["DE", "DE", "IR"]})


def tx(*rows):
    base = {
        "txn_type": "invoice",
        "vendor_id": "V001",
        "vendor_name": "Muster AG",
        "vendor_country": "DE",
        "invoice_no": None,
        "requester_id": "E010",
        "approver_id": "E009",
        "expense_category": None,
        "nights": None,
    }
    out = []
    for i, r in enumerate(rows, start=1):
        row = {**base, "txn_id": f"T{i:05d}", "invoice_no": f"INV-{i}", **r}
        row["booked_at"] = pd.Timestamp(row["booked_at"])
        row["approved_at"] = pd.Timestamp(row.get("approved_at", row["booked_at"]))
        out.append(row)
    df = pd.DataFrame(out)
    df["nights"] = df["nights"].astype("Int64")
    return df


def test_split_invoice_flagged():
    t = tx(
        {"booked_at": "2026-03-02 10:00", "amount_eur": 4_800.0},
        {"booked_at": "2026-03-05 11:00", "amount_eur": 4_950.0},
    )
    flags = rules.split_invoices(t, VENDORS)
    assert len(flags) == 1
    assert flags[0].txn_ids == ("T00001", "T00002")
    assert flags[0].clause == "PROC-4.2"


def test_split_invoice_not_flagged_when_far_apart_or_other_requester():
    t = tx(
        {"booked_at": "2026-03-02 10:00", "amount_eur": 4_800.0},
        {"booked_at": "2026-04-20 10:00", "amount_eur": 4_900.0},
        {"booked_at": "2026-03-03 10:00", "amount_eur": 4_900.0, "requester_id": "E011"},
    )
    assert rules.split_invoices(t, VENDORS) == []


def test_same_invoice_twice_is_not_a_split():
    t = tx(
        {"booked_at": "2026-03-02 10:00", "amount_eur": 4_800.0, "invoice_no": "INV-7"},
        {"booked_at": "2026-03-05 11:00", "amount_eur": 4_800.0, "invoice_no": "INV-7"},
    )
    assert rules.split_invoices(t, VENDORS) == []
    assert len(rules.duplicate_payments(t, VENDORS)) == 1


def test_duplicate_payment_same_invoice_number():
    t = tx(
        {"booked_at": "2026-05-04 09:00", "amount_eur": 1_234.56, "invoice_no": "INV-9"},
        {"booked_at": "2026-05-18 09:00", "amount_eur": 1_234.56, "invoice_no": "INV-9"},
    )
    flags = rules.duplicate_payments(t, VENDORS)
    assert len(flags) == 1 and flags[0].severity == "high"
    assert flags[0].clause == "PAY-4.1"


def test_duplicate_payment_outside_window_not_flagged():
    t = tx(
        {"booked_at": "2026-01-04 09:00", "amount_eur": 1_234.56},
        {"booked_at": "2026-03-18 09:00", "amount_eur": 1_234.56},
    )
    assert rules.duplicate_payments(t, VENDORS) == []


def test_unknown_vendor():
    t = tx(
        {"booked_at": "2026-02-02 10:00", "amount_eur": 2_000.5, "vendor_id": "V901"},
        {"booked_at": "2026-02-02 10:00", "amount_eur": 2_000.5, "vendor_id": "V002"},
    )
    flags = rules.unknown_vendors(t, VENDORS)
    assert [f.txn_ids for f in flags] == [("T00001",)]
    assert flags[0].clause == "PROC-2.1"


def test_self_approval_mentions_after_hours():
    t = tx(
        {
            "booked_at": "2026-06-05 10:00",  # Friday
            "approved_at": "2026-06-06 14:00",  # Saturday
            "amount_eur": 3_000.1,
            "approver_id": "E010",
        },
        {"booked_at": "2026-06-05 10:00", "amount_eur": 3_000.1},
    )
    flags = rules.self_approvals(t, VENDORS)
    assert len(flags) == 1
    assert flags[0].clause == "PAY-3.1"
    assert "outside business hours" in flags[0].reason


def test_round_amount_high_risk_only_when_both():
    t = tx(
        {"booked_at": "2026-07-01 10:00", "amount_eur": 10_000.0, "vendor_id": "V061",
         "vendor_country": "IR"},
        {"booked_at": "2026-07-01 10:00", "amount_eur": 10_000.0},  # round, but DE
        {"booked_at": "2026-07-01 10:00", "amount_eur": 9_870.4, "vendor_id": "V061",
         "vendor_country": "IR"},  # high-risk, not round
    )
    flags = rules.round_amount_high_risk(t, VENDORS)
    assert [f.txn_ids for f in flags] == [("T00001",)]


def test_expense_cap_hotel_is_per_night():
    t = tx(
        {"booked_at": "2026-08-03 10:00", "txn_type": "expense", "vendor_id": None,
         "expense_category": "hotel", "nights": 3, "amount_eur": 510.0},  # 170/night: ok
        {"booked_at": "2026-08-03 10:00", "txn_type": "expense", "vendor_id": None,
         "expense_category": "hotel", "nights": 1, "amount_eur": 320.0},  # over cap
        {"booked_at": "2026-08-03 10:00", "txn_type": "expense", "vendor_id": None,
         "expense_category": "meals", "amount_eur": 75.0},  # over 60
    )
    flags = rules.expense_over_cap(t, VENDORS)
    assert {f.txn_ids[0]: f.clause for f in flags} == {"T00002": "TE-3.2", "T00003": "TE-3.1"}
