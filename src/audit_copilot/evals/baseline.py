"""Regression gate: thresholds plus the expected finding for every planted case.

``evals/baseline.json`` is reviewed and committed. CI fails when a run falls below a
threshold on any seed, or when a planted case is no longer found with its expected clause.
Token use more than ``token_tolerance`` above the baseline is reported as a warning.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from audit_copilot.evals.suite import EvalResult

DEFAULT_THRESHOLDS: dict[str, dict[str, float]] = {
    "screening_recall": {"min": 1.0},
    "correct_policy": {"min": 1.0},
    "red_flag_accuracy": {"min": 1.0},
    "planted_confirmed": {"min": 1.0},
    "citation_validity": {"min": 1.0},
    "review_routing": {"min": 1.0},
    "false_alarm_rate": {"max": 0.10},
}


@dataclass
class GateResult:
    passed: bool
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "failures": self.failures, "warnings": self.warnings}


def make_baseline(result: EvalResult, thresholds: dict | None = None,
                  token_tolerance: float = 0.25) -> dict[str, Any]:
    expected = {}
    tokens = {}
    for s in result.seeds:
        expected[str(s.seed)] = sorted(
            [{"planted_case": r.planted_case, "red_flag": r.expected["red_flag"],
              "clause": r.expected["clause"]}
             for r in s.records if r.planted_case],
            key=lambda x: x["planted_case"],
        )
        tokens[str(s.seed)] = s.metrics["tokens_per_audit"]
    return {
        "description": "Regression baseline for audit-copilot eval. Review changes before "
                       "committing: every planted case must keep its expected clause.",
        "llm": result.llm,
        "config": result.to_dict()["config"],
        "thresholds": copy.deepcopy(thresholds or DEFAULT_THRESHOLDS),
        "token_tolerance": token_tolerance,
        "tokens_per_audit": tokens,
        "expected_findings": expected,
    }


def load_baseline(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_baseline(baseline: dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")


def check(result: EvalResult, baseline: dict[str, Any]) -> GateResult:
    failures: list[str] = []
    warnings: list[str] = []
    thresholds = baseline.get("thresholds", DEFAULT_THRESHOLDS)

    for s in result.seeds:
        for metric, rule in thresholds.items():
            value = s.metrics.get(metric)
            if value is None:
                continue
            if "min" in rule and value < rule["min"]:
                failures.append(f"seed {s.seed}: {metric} {value:.2%} below {rule['min']:.0%}")
            if "max" in rule and value > rule["max"]:
                failures.append(f"seed {s.seed}: {metric} {value:.2%} above {rule['max']:.0%}")

        expected = baseline.get("expected_findings", {}).get(str(s.seed))
        if expected is None:
            warnings.append(f"seed {s.seed}: not in the baseline, only thresholds checked")
            continue
        by_case = {r.planted_case: r for r in s.records if r.planted_case}
        for exp in expected:
            rec = by_case.get(exp["planted_case"])
            if rec is None or rec.actual is None:
                failures.append(f"seed {s.seed} {exp['planted_case']} ({exp['red_flag']}): "
                                "no longer investigated")
                continue
            cited = [c["ref"] for c in rec.actual["citations"] if c["kind"] == "clause"]
            if not rec.actual["is_finding"]:
                failures.append(f"seed {s.seed} {exp['planted_case']} ({exp['red_flag']}): "
                                f"cleared instead of reported ({rec.case_id})")
            elif exp["clause"] not in cited:
                failures.append(f"seed {s.seed} {exp['planted_case']} ({exp['red_flag']}): "
                                f"expected {exp['clause']}, cited {cited or 'nothing'} "
                                f"({rec.case_id})")

        base_tokens = baseline.get("tokens_per_audit", {}).get(str(s.seed))
        tol = baseline.get("token_tolerance", 0.25)
        if base_tokens and result.llm == baseline.get("llm"):
            now = s.metrics["tokens_per_audit"]
            if now > base_tokens * (1 + tol):
                warnings.append(f"seed {s.seed}: tokens {now:,} vs baseline {base_tokens:,} "
                                f"(+{now / base_tokens - 1:.0%})")

    return GateResult(passed=not failures, failures=failures, warnings=warnings)
