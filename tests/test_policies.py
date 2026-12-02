"""Code and policy text must agree: every cited clause exists, every limit is written down."""

import re
from pathlib import Path

from audit_copilot import config

POLICY_DIR = Path(__file__).resolve().parents[1] / "policies"


def _all_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted(POLICY_DIR.glob("*.md")))


def _clause_ids(text: str) -> set[str]:
    return set(re.findall(r"^((?:PAY|PROC|TE)-\d+\.\d+)\s", text, flags=re.MULTILINE))


def test_three_policies_exist():
    names = {p.stem for p in POLICY_DIR.glob("*.md")}
    assert names == {"payment_approval", "procurement", "travel_expenses"}


def test_every_cited_clause_is_defined():
    defined = _clause_ids(_all_text())
    cited = (
        set(config.CLAUSES.values())
        | set(config.EXPENSE_CAP_CLAUSES.values())
        | {config.AFTER_HOURS_CLAUSE}
    )
    assert cited <= defined, cited - defined


def _eur(x: float) -> str:
    return f"EUR {x:,.0f}"


def test_limits_in_code_are_written_in_policies():
    text = _all_text()
    for role in ("team_lead", "head"):
        assert _eur(config.APPROVAL_LIMITS[role]) in text
    for cap in config.EXPENSE_CAPS.values():
        assert _eur(cap) in text
    assert _eur(config.ROUND_AMOUNT_UNIT) in text
    assert f"{config.SPLIT_WINDOW_DAYS} days" in text
    assert f"{config.DUPLICATE_WINDOW_DAYS} days" in text
    start, end = config.BUSINESS_HOURS
    assert f"{start:02d}:00 and {end:02d}:00" in text
    for country in config.HIGH_RISK_COUNTRIES:
        assert f"- {country} " in text
