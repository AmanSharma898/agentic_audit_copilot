"""Deterministic red-flag rules. Each rule returns flags that cite the governing clause.

Rules are cheap, explainable and give every candidate a measurable trigger; the LLM agents
(milestone 2) only investigate what screening hands them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from audit_copilot import config

SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2}


@dataclass(frozen=True)
class Flag:
    rule: str
    txn_ids: tuple[str, ...]
    clause: str | None
    severity: str
    reason: str


def _invoices(tx: pd.DataFrame) -> pd.DataFrame:
    return tx[tx.txn_type == "invoice"]


def _eur(x: float) -> str:
    return f"EUR {x:,.2f}"


def split_invoices(tx: pd.DataFrame, vendors: pd.DataFrame) -> list[Flag]:
    limit = config.TEAM_LEAD_LIMIT
    band = _invoices(tx)
    band = band[(band.amount_eur >= config.SPLIT_BAND_SHARE * limit) & (band.amount_eur < limit)]
    # A split produces different invoices; the same invoice number twice is a duplicate.
    band = band.sort_values("booked_at").drop_duplicates(["vendor_id", "invoice_no"])
    flags: list[Flag] = []
    window = pd.Timedelta(days=config.SPLIT_WINDOW_DAYS)
    for (vendor, requester), g in band.sort_values("booked_at").groupby(
        ["vendor_id", "requester_id"]
    ):
        rows = g.to_dict("records")
        i = 0
        while i < len(rows):
            j = i
            while j + 1 < len(rows) and rows[j + 1]["booked_at"] - rows[i]["booked_at"] <= window:
                j += 1
            cluster = rows[i : j + 1]
            total = sum(r["amount_eur"] for r in cluster)
            if len(cluster) >= 2 and total > limit:
                flags.append(
                    Flag(
                        rule="split_invoice",
                        txn_ids=tuple(r["txn_id"] for r in cluster),
                        clause=config.CLAUSES["split_invoice"],
                        severity="high",
                        reason=(
                            f"{len(cluster)} invoices from {vendor} requested by {requester} "
                            f"within {config.SPLIT_WINDOW_DAYS} days, each below the "
                            f"{_eur(limit)} approval limit, together {_eur(total)}"
                        ),
                    )
                )
                i = j + 1
            else:
                i += 1
    return flags


def duplicate_payments(tx: pd.DataFrame, vendors: pd.DataFrame) -> list[Flag]:
    inv = _invoices(tx).sort_values("booked_at")
    flags: list[Flag] = []
    seen: set[tuple[str, ...]] = set()
    window = pd.Timedelta(days=config.DUPLICATE_WINDOW_DAYS)
    for (vendor, amount), g in inv.groupby(["vendor_id", "amount_eur"]):
        if len(g) < 2:
            continue
        rows = g.to_dict("records")
        for a, b in zip(rows, rows[1:], strict=False):
            if b["booked_at"] - a["booked_at"] > window:
                continue
            ids = (a["txn_id"], b["txn_id"])
            if ids in seen:
                continue
            seen.add(ids)
            same_no = a["invoice_no"] == b["invoice_no"]
            what = f"same invoice number {a['invoice_no']}" if same_no else "different numbers"
            days = (b["booked_at"] - a["booked_at"]).days
            flags.append(
                Flag(
                    rule="duplicate_payment",
                    txn_ids=ids,
                    clause=config.CLAUSES["duplicate_payment"],
                    severity="high" if same_no else "medium",
                    reason=f"{vendor} paid {_eur(amount)} twice, {days} days apart ({what})",
                )
            )
    return flags


def unknown_vendors(tx: pd.DataFrame, vendors: pd.DataFrame) -> list[Flag]:
    known = set(vendors.vendor_id)
    inv = _invoices(tx)
    bad = inv[~inv.vendor_id.isin(known)]
    return [
        Flag(
            rule="unknown_vendor",
            txn_ids=(r.txn_id,),
            clause=config.CLAUSES["unknown_vendor"],
            severity="high",
            reason=f"payment of {_eur(r.amount_eur)} to {r.vendor_id} ({r.vendor_name}), "
            "which is not in the vendor master data",
        )
        for r in bad.itertuples()
    ]


def _outside_hours(ts: pd.Timestamp) -> bool:
    start, end = config.BUSINESS_HOURS
    return ts.weekday() >= 5 or not (start <= ts.hour < end)


def self_approvals(tx: pd.DataFrame, vendors: pd.DataFrame) -> list[Flag]:
    bad = tx[tx.requester_id == tx.approver_id]
    flags = []
    for r in bad.itertuples():
        after = _outside_hours(r.approved_at)
        when = f", approved outside business hours ({r.approved_at:%a %H:%M})"
        flags.append(
            Flag(
                rule="self_approval",
                txn_ids=(r.txn_id,),
                clause=config.CLAUSES["self_approval"],
                severity="high",
                reason=f"segregation of duties: {r.requester_id} requested a payment of "
                f"{_eur(r.amount_eur)} ({r.txn_type}) and approved it themselves"
                + (when if after else ""),
            )
        )
    return flags


def round_amount_high_risk(tx: pd.DataFrame, vendors: pd.DataFrame) -> list[Flag]:
    inv = _invoices(tx)
    bad = inv[
        inv.vendor_country.isin(config.HIGH_RISK_COUNTRIES)
        & (inv.amount_eur % config.ROUND_AMOUNT_UNIT == 0)
    ]
    return [
        Flag(
            rule="round_amount_high_risk",
            txn_ids=(r.txn_id,),
            clause=config.CLAUSES["round_amount_high_risk"],
            severity="high",
            reason=f"round sum of {_eur(r.amount_eur)} to {r.vendor_id} in high-risk "
            f"jurisdiction {r.vendor_country}",
        )
        for r in bad.itertuples()
    ]


def expense_over_cap(tx: pd.DataFrame, vendors: pd.DataFrame) -> list[Flag]:
    exp = tx[(tx.txn_type == "expense") & tx.expense_category.isin(config.EXPENSE_CAPS)]
    flags = []
    for r in exp.itertuples():
        cap = config.EXPENSE_CAPS[r.expense_category]
        units = int(r.nights) if r.expense_category == "hotel" and pd.notna(r.nights) else 1
        per_unit = r.amount_eur / units
        if per_unit <= cap:
            continue
        unit = {"hotel": "per night", "taxi": "per ride"}.get(r.expense_category, "per claim")
        flags.append(
            Flag(
                rule="expense_over_cap",
                txn_ids=(r.txn_id,),
                clause=config.EXPENSE_CAP_CLAUSES[r.expense_category],
                severity="medium" if per_unit <= 1.5 * cap else "high",
                reason=f"{r.expense_category} claim of {_eur(per_unit)} {unit} by "
                f"{r.requester_id}, cap is {_eur(cap)}",
            )
        )
    return flags


RULES: dict[str, Callable[[pd.DataFrame, pd.DataFrame], list[Flag]]] = {
    "split_invoice": split_invoices,
    "duplicate_payment": duplicate_payments,
    "unknown_vendor": unknown_vendors,
    "self_approval": self_approvals,
    "round_amount_high_risk": round_amount_high_risk,
    "expense_over_cap": expense_over_cap,
}


def run_rules(tx: pd.DataFrame, vendors: pd.DataFrame) -> list[Flag]:
    flags: list[Flag] = []
    for rule in RULES.values():
        flags.extend(rule(tx, vendors))
    return flags
