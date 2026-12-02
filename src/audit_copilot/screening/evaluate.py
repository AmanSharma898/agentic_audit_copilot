"""Score screening against the planted ground truth.

A planted case counts as detected when a flag from its expected rule covers at least one of
its transactions. Precision is measured per transaction: the share of flagged transactions
that belong to a planted case.
"""

from __future__ import annotations

import pandas as pd

from audit_copilot.screening.pipeline import ScreeningResult


def evaluate(result: ScreeningResult, ground_truth: pd.DataFrame) -> dict:
    by_rule: dict[str, set[str]] = {}
    for f in result.flags:
        by_rule.setdefault(f.rule, set()).update(f.txn_ids)

    per_flag: dict[str, dict[str, int]] = {}
    missed: list[str] = []
    for (case_id, red_flag), g in ground_truth.groupby(["case_id", "red_flag"]):
        stats = per_flag.setdefault(red_flag, {"cases": 0, "detected": 0})
        stats["cases"] += 1
        if by_rule.get(red_flag, set()) & set(g.txn_id):
            stats["detected"] += 1
        else:
            missed.append(case_id)

    cases = sum(s["cases"] for s in per_flag.values())
    detected = sum(s["detected"] for s in per_flag.values())
    flagged = result.flagged_txn_ids
    rule_flagged = set().union(*by_rule.values()) if by_rule else set()
    planted = set(ground_truth.txn_id)
    return {
        "cases": cases,
        "cases_detected": detected,
        "recall": detected / cases if cases else 0.0,
        "missed_cases": sorted(missed),
        "flagged_txns": len(flagged),
        "precision": len(flagged & planted) / len(flagged) if flagged else 0.0,
        "rule_precision": (
            len(rule_flagged & planted) / len(rule_flagged) if rule_flagged else 0.0
        ),
        "per_flag": per_flag,
    }


def format_report(metrics: dict) -> str:
    lines = [
        f"Planted cases detected: {metrics['cases_detected']}/{metrics['cases']} "
        f"(recall {metrics['recall']:.0%})",
        f"Flagged transactions:   {metrics['flagged_txns']} "
        f"(precision {metrics['precision']:.0%}, rules only {metrics['rule_precision']:.0%})",
        "",
        f"{'red flag':<26}{'detected':>10}",
    ]
    for flag, s in sorted(metrics["per_flag"].items()):
        lines.append(f"{flag:<26}{s['detected']:>5}/{s['cases']:<4}")
    if metrics["missed_cases"]:
        lines.append(f"\nMissed: {', '.join(metrics['missed_cases'])}")
    return "\n".join(lines)
