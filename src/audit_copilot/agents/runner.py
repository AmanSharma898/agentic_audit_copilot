"""Run the case graph over every screened case and score the findings."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from audit_copilot.agents.schemas import Case, Finding
from audit_copilot.graph import Deps, build_graph


@dataclass
class CaseResult:
    case: Case
    finding: Finding | None
    guardrail: dict[str, Any] | None
    needs_review: bool
    review_reasons: list[str]
    security_flags: list[str]
    trace: list[dict[str, Any]] = field(repr=False)
    status: str = "auto_accepted"
    review: dict[str, Any] | None = None

    @property
    def accepted(self) -> bool:
        return bool(self.guardrail and self.guardrail["passed"])

    def _usage(self, key: str) -> int:
        return sum(e.get("usage", {}).get(key, 0) for e in self.trace)

    @property
    def prompt_tokens(self) -> int:
        return self._usage("prompt_tokens")

    @property
    def completion_tokens(self) -> int:
        return self._usage("completion_tokens")

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "case": self.case.model_dump(),
            "finding": self.finding.model_dump() if self.finding else None,
            "guardrail": self.guardrail,
            "needs_review": self.needs_review,
            "review_reasons": self.review_reasons,
            "security_flags": self.security_flags,
            "status": self.status,
            "review": self.review,
            "tokens": self.tokens,
            "trace": self.trace,
        }


def result_from_state(state: dict[str, Any]) -> CaseResult:
    return CaseResult(
        case=Case.model_validate(state["case"]),
        finding=Finding.model_validate(state["finding"]) if state.get("finding") else None,
        guardrail=state.get("guardrail"),
        needs_review=state.get("needs_review", True),
        review_reasons=state.get("review_reasons", []),
        security_flags=state.get("security_flags", []),
        trace=state.get("trace", []),
        status=state.get("status", "awaiting_review"),
        review=state.get("review"),
    )


def investigate(cases: Iterable[Case], deps: Deps) -> list[CaseResult]:
    """Run every case to the end without pausing (no human review step)."""
    graph = build_graph(deps, human_review=False)
    return [
        result_from_state(
            graph.invoke({"case": case.model_dump()}, config={"recursion_limit": 60})
        )
        for case in cases
    ]


def evaluate_findings(results: list[CaseResult], ground_truth: pd.DataFrame) -> dict[str, Any]:
    """Score findings against the planted cases.

    - correct_policy: share of planted cases whose finding cites the planted clause
    - citation_validity: share of findings whose every citation exists (guardrail passed)
    - planted_confirmed: share of planted cases the agents report as a finding
    """
    txn_to_case: dict[str, Any] = {}
    for r in results:
        for t in r.case.txn_ids:
            txn_to_case[t] = r
    planted = ground_truth.groupby("case_id").agg(
        red_flag=("red_flag", "first"), clause=("clause", "first"), txn_ids=("txn_id", list)
    )
    correct = confirmed = covered = 0
    misses: list[str] = []
    for case_id, row in planted.iterrows():
        r = next((txn_to_case[t] for t in row.txn_ids if t in txn_to_case), None)
        if r is None or r.finding is None:
            misses.append(f"{case_id}: not investigated")
            continue
        covered += 1
        if r.finding.is_finding:
            confirmed += 1
        if row.clause in r.finding.clause_refs():
            correct += 1
        else:
            misses.append(
                f"{case_id}: expected {row.clause}, cited {r.finding.clause_refs() or 'none'}"
            )
    n = len(planted)
    with_finding = [r for r in results if r.finding is not None]
    return {
        "cases_investigated": len(results),
        "planted_cases": n,
        "planted_covered": covered,
        "planted_confirmed": confirmed / n if n else 0.0,
        "correct_policy": correct / n if n else 0.0,
        "citation_validity": (
            sum(r.accepted for r in with_finding) / len(with_finding) if with_finding else 0.0
        ),
        "sent_to_review": sum(r.needs_review for r in results),
        "tokens": sum(r.tokens for r in results),
        "misses": misses,
    }
