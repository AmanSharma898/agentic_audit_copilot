"""Turn screening output into cases: flags that share a transaction become one case."""

from __future__ import annotations

from audit_copilot.agents.schemas import Case
from audit_copilot.screening.pipeline import ScreeningResult
from audit_copilot.screening.rules import SEVERITY_ORDER


def build_cases(result: ScreeningResult) -> list[Case]:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        parent[find(a)] = find(b)

    for f in result.flags:
        for t in f.txn_ids:
            find(t)
        for a, b in zip(f.txn_ids, f.txn_ids[1:], strict=False):
            union(a, b)

    groups: dict[str, dict] = {}
    for f in result.flags:
        g = groups.setdefault(
            find(f.txn_ids[0]),
            {"txn_ids": set(), "rules": [], "clauses": [], "reasons": [], "severity": "low"},
        )
        g["txn_ids"].update(f.txn_ids)
        if f.rule not in g["rules"]:
            g["rules"].append(f.rule)
        if f.clause and f.clause not in g["clauses"]:
            g["clauses"].append(f.clause)
        g["reasons"].append(f.reason)
        if SEVERITY_ORDER[f.severity] > SEVERITY_ORDER[g["severity"]]:
            g["severity"] = f.severity

    scores = dict(zip(result.scores.txn_id, result.scores.anomaly_score, strict=True))
    rule_txns = {t for g in groups.values() for t in g["txn_ids"]}
    anomalies = result.scores[result.scores.is_anomaly & ~result.scores.txn_id.isin(rule_txns)]

    drafts: list[dict] = []
    for g in groups.values():
        ids = sorted(g["txn_ids"])
        drafts.append(
            {
                "txn_ids": ids,
                "rules": g["rules"],
                "suggested_clauses": g["clauses"],
                "reasons": g["reasons"],
                "severity": g["severity"],
                "anomaly_score": round(max(scores[t] for t in ids), 4),
            }
        )
    for r in anomalies.sort_values("anomaly_score", ascending=False).itertuples():
        drafts.append(
            {
                "txn_ids": [r.txn_id],
                "rules": ["anomaly"],
                "suggested_clauses": [],
                "reasons": ["unusual compared with similar transactions (anomaly model)"],
                "severity": "low",
                "anomaly_score": round(float(r.anomaly_score), 4),
            }
        )
    drafts.sort(key=lambda d: (-SEVERITY_ORDER[d["severity"]], d["rules"] == ["anomaly"],
                               d["txn_ids"][0]))
    return [Case(case_id=f"CASE-{i:03d}", **d) for i, d in enumerate(drafts, start=1)]
