"""Collect everything the audit report shows into one structure; renderers only lay it out."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from audit_copilot import config
from audit_copilot.guardrails.input import mask_text
from audit_copilot.rag.index import PolicyIndex
from audit_copilot.tools.sql import TransactionStore

RISK_ORDER = {"high": 0, "medium": 1, "low": 2}
RED_FLAG_LABELS = {
    "split_invoice": "Split invoices",
    "duplicate_payment": "Duplicate payment",
    "unknown_vendor": "Unknown vendor",
    "self_approval": "Self-approval",
    "round_amount_high_risk": "Round sum to high-risk country",
    "expense_over_cap": "Expense above cap",
    "anomaly": "Anomaly",
}
STATUS_LABELS = {
    "auto_accepted": "accepted without review",
    "approved": "approved by reviewer",
    "edited": "edited by reviewer",
    "rejected": "rejected by reviewer",
    "awaiting_review": "awaiting review",
    "failed": "investigation failed",
}


@dataclass
class ClauseRef:
    clause_id: str
    policy: str
    text: str


@dataclass
class TxnRef:
    txn_id: str
    date: str
    kind: str
    amount_eur: float
    counterparty: str
    requester: str
    approver: str
    approved_at: str


@dataclass
class ReportItem:
    case_id: str
    title: str
    red_flag: str
    risk_level: str
    confidence: float | None
    rationale: str
    status: str
    clauses: list[ClauseRef]
    transactions: list[TxnRef]
    review: dict[str, Any] | None
    review_reasons: list[str]

    @property
    def status_label(self) -> str:
        return STATUS_LABELS.get(self.status, self.status)

    @property
    def red_flag_label(self) -> str:
        return RED_FLAG_LABELS.get(self.red_flag, self.red_flag)


@dataclass
class ReportData:
    run_id: str
    company: str
    generated_at: str
    period: tuple[str, str]
    model: str
    draft: bool
    screening: dict[str, Any]
    summary: dict[str, Any]
    findings: list[ReportItem] = field(default_factory=list)
    cleared: list[ReportItem] = field(default_factory=list)
    rejected: list[ReportItem] = field(default_factory=list)
    pending: list[ReportItem] = field(default_factory=list)
    failed: list[ReportItem] = field(default_factory=list)
    integrity: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _txn(row: dict[str, Any]) -> TxnRef:
    if row.get("vendor_id"):
        party = f"{row['vendor_id']} {row.get('vendor_name') or ''} ({row.get('vendor_country')})"
    else:
        nights = f", {row['nights']} nights" if row.get("nights") else ""
        party = f"{row.get('expense_category')} expense{nights}"
    return TxnRef(
        txn_id=row["txn_id"],
        date=str(row["booked_at"])[:10],
        kind=row["txn_type"],
        amount_eur=float(row["amount_eur"]),
        counterparty=mask_text(party.strip())[0],
        requester=row["requester_id"],
        approver=row["approver_id"],
        approved_at=str(row["approved_at"])[:16].replace("T", " "),
    )


def _item(state: dict[str, Any], store: TransactionStore, index: PolicyIndex) -> ReportItem:
    case = state["case"]
    f = state.get("finding") or {}
    clause_ids = [c["ref"] for c in f.get("citations", []) if c["kind"] == "clause"]
    txn_ids = list(dict.fromkeys(
        [c["ref"] for c in f.get("citations", []) if c["kind"] == "transaction"]
        or case["txn_ids"]
    ))
    clauses = [
        ClauseRef(c.clause_id, c.policy_title, c.text)
        for cid in clause_ids if (c := index.get(cid)) is not None
    ]
    return ReportItem(
        case_id=case["case_id"],
        title=f.get("title") or "Investigation incomplete",
        red_flag=f.get("red_flag") or ",".join(case["rules"]),
        risk_level=f.get("risk_level") or "n/a",
        confidence=f.get("confidence"),
        rationale=f.get("rationale") or "; ".join(state.get("review_reasons") or []),
        status=state.get("status", "awaiting_review"),
        clauses=clauses,
        transactions=[_txn(r) for r in store.get_transactions(txn_ids)],
        review=state.get("review"),
        review_reasons=state.get("review_reasons") or [],
    )


def build_report(
    audit: dict[str, Any],
    states: list[dict[str, Any]],
    store: TransactionStore,
    index: PolicyIndex,
    integrity: dict[str, Any],
    *,
    draft: bool,
) -> ReportData:
    data = ReportData(
        run_id=audit["run_id"],
        company=config.COMPANY_NAME,
        generated_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        period=store.period(),
        model=audit["llm"],
        draft=draft,
        screening=audit.get("screening") or {},
        summary={},
        integrity=integrity,
    )
    for state in states:
        item = _item(state, store, index)
        is_finding = bool((state.get("finding") or {}).get("is_finding"))
        if item.status == "failed":
            data.failed.append(item)
        elif item.status == "awaiting_review":
            data.pending.append(item)
        elif item.status == "rejected":
            data.rejected.append(item)
        elif is_finding:
            data.findings.append(item)
        else:
            data.cleared.append(item)
    data.findings.sort(key=lambda i: (RISK_ORDER.get(i.risk_level, 9), i.case_id))

    by_risk = {r: sum(i.risk_level == r for i in data.findings) for r in ("high", "medium", "low")}
    by_flag: dict[str, int] = {}
    for i in data.findings:
        by_flag[i.red_flag_label] = by_flag.get(i.red_flag_label, 0) + 1
    statuses = [s.get("status") for s in states]
    data.summary = {
        "cases": len(states),
        "findings": len(data.findings),
        "by_risk": by_risk,
        "by_red_flag": dict(sorted(by_flag.items(), key=lambda kv: -kv[1])),
        "reviewed": {k: statuses.count(k) for k in
                     ("auto_accepted", "approved", "edited", "rejected", "awaiting_review",
                      "failed")},
        "amount_at_issue_eur": round(sum(
            t.amount_eur for i in data.findings for t in i.transactions
        ), 2),
    }
    return data
