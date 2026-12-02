"""Policy parameters shared by the data generator, the screening rules and the tests.

These numbers are the machine-readable side of the documents in ``policies/``.
``tests/test_policies.py`` checks that every clause ID and every limit used here is
actually written in those documents, so code and policy text cannot drift apart.
"""

from __future__ import annotations

COMPANY_NAME = "Nordwind Industrietechnik GmbH"  # fictional

# Payment approval limits (PAY-2.1), in EUR, inclusive.
APPROVAL_LIMITS: dict[str, float] = {
    "staff": 0.0,
    "team_lead": 5_000.0,
    "head": 25_000.0,
    "cfo": float("inf"),
}
TEAM_LEAD_LIMIT = APPROVAL_LIMITS["team_lead"]

# Split-invoice detection (PROC-4.2): several invoices from one vendor and one requester,
# each in the band just below an approval limit, inside a short window, adding up to more
# than the limit.
SPLIT_BAND_SHARE = 0.85  # "just under" = at least 85 % of the limit
SPLIT_WINDOW_DAYS = 10

# Duplicate payments (PAY-4.1): same vendor and amount inside this window.
DUPLICATE_WINDOW_DAYS = 30

# Business hours for approvals (PAY-3.2): weekdays, 07:00 to 19:00.
BUSINESS_HOURS = (7, 19)

# High-risk jurisdictions (PAY-5.1, Annex A). Illustrative: the FATF "call for action" list.
HIGH_RISK_COUNTRIES: frozenset[str] = frozenset({"IR", "KP", "MM"})
ROUND_AMOUNT_UNIT = 1_000  # PAY-5.2: round sums are whole multiples of EUR 1,000

# Travel and expense caps (TE-3.x), in EUR. Hotel is per night.
EXPENSE_CAPS: dict[str, float] = {
    "meals": 60.0,
    "hotel": 180.0,
    "taxi": 80.0,
}

# Red flag -> governing policy clause. Screening findings cite these IDs.
CLAUSES: dict[str, str] = {
    "split_invoice": "PROC-4.2",
    "duplicate_payment": "PAY-4.1",
    "unknown_vendor": "PROC-2.1",
    "self_approval": "PAY-3.1",
    "round_amount_high_risk": "PAY-5.2",
    "expense_over_cap": "TE-3.1",  # meals; hotel and taxi use TE-3.2 / TE-3.3
}
EXPENSE_CAP_CLAUSES: dict[str, str] = {
    "meals": "TE-3.1",
    "hotel": "TE-3.2",
    "taxi": "TE-3.3",
}
# Aggravating circumstance cited alongside a self-approval outside business hours.
AFTER_HOURS_CLAUSE = "PAY-3.2"

RED_FLAGS: tuple[str, ...] = tuple(CLAUSES)
