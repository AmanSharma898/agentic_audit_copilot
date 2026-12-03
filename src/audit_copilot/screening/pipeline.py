"""Screening stage: rules plus anomaly model, merged into one candidate list."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from audit_copilot.screening.anomaly import anomaly_scores
from audit_copilot.screening.rules import SEVERITY_ORDER, Flag, run_rules


@dataclass
class ScreeningResult:
    flags: list[Flag]
    candidates: pd.DataFrame
    scores: pd.DataFrame = field(repr=False)

    @property
    def flagged_txn_ids(self) -> set[str]:
        return set(self.candidates.txn_id)


def screen(
    transactions: pd.DataFrame,
    vendors: pd.DataFrame,
    *,
    contamination: float = 0.01,
    seed: int = 0,
) -> ScreeningResult:
    flags = run_rules(transactions, vendors)
    scores = anomaly_scores(transactions, contamination=contamination, seed=seed)
    return combine(flags, scores)


def combine(flags: list[Flag], scores: pd.DataFrame) -> ScreeningResult:
    """Merge rule flags and anomaly scores into one candidate list. Used for local screening
    and for screening results read back from the Databricks gold tables."""
    rows: dict[str, dict] = {}
    for f in flags:
        for txn_id in f.txn_ids:
            row = rows.setdefault(
                txn_id, {"txn_id": txn_id, "rules": [], "clauses": [], "severity": "low"}
            )
            row["rules"].append(f.rule)
            if f.clause and f.clause not in row["clauses"]:
                row["clauses"].append(f.clause)
            if SEVERITY_ORDER[f.severity] > SEVERITY_ORDER[row["severity"]]:
                row["severity"] = f.severity

    for r in scores[scores.is_anomaly].itertuples():
        row = rows.setdefault(
            r.txn_id, {"txn_id": r.txn_id, "rules": [], "clauses": [], "severity": "low"}
        )
        row["rules"].append("anomaly")

    candidates = pd.DataFrame(
        rows.values(), columns=["txn_id", "rules", "clauses", "severity"]
    )
    candidates = candidates.merge(scores, on="txn_id", how="left")
    candidates["rules"] = candidates["rules"].map(lambda xs: ",".join(sorted(set(xs))))
    candidates["clauses"] = candidates["clauses"].map(",".join)
    candidates["_sev"] = candidates["severity"].map(SEVERITY_ORDER)
    candidates = (
        candidates.sort_values(["_sev", "anomaly_score"], ascending=[False, False])
        .drop(columns="_sev")
        .reset_index(drop=True)
    )
    return ScreeningResult(flags=flags, candidates=candidates, scores=scores)
