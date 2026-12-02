"""Write eval results to files other tools can read.

``eval_cases.jsonl`` uses the field names common to LLM evaluation tools (``input``,
``actual_output``, ``expected_output``, ``retrieval_context``), one line per investigated case,
so the LLM Eval Agent (or DeepEval, Ragas and similar) can score and track the same cases.
"""

from __future__ import annotations

import json
from pathlib import Path

from audit_copilot.evals.baseline import GateResult
from audit_copilot.evals.suite import EvalResult


def _input_text(rec) -> str:
    lines = [f"Case {rec.case_id}: investigate these transactions and write an audit finding."]
    for t in rec.transactions:
        party = t.get("vendor_id") or t.get("expense_category")
        lines.append(
            f"- {t['txn_id']} {t['txn_type']} EUR {t['amount_eur']:,.2f} {party}, "
            f"requested by {t['requester_id']}, approved by {t['approver_id']} "
            f"at {t['approved_at']}"
        )
    return "\n".join(lines)


def write_jsonl(result: EvalResult, path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for s in result.seeds:
            for r in s.records:
                fh.write(json.dumps({
                    "id": f"seed-{s.seed}/{r.case_id}",
                    "input": _input_text(r),
                    "actual_output": r.actual,
                    "expected_output": r.expected,
                    "retrieval_context": [f"{c['clause_id']}: {c['text']}" for c in r.context],
                    "scores": r.scores,
                    "metadata": {
                        "seed": s.seed,
                        "planted_case": r.planted_case,
                        "model": result.llm,
                        "needs_review": r.needs_review,
                        "review_reasons": r.review_reasons,
                        "tokens": r.tokens,
                    },
                }, default=str) + "\n")
                n += 1
    return n


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def write_markdown(result: EvalResult, gate: GateResult | None, path: str | Path) -> str:
    agg = result.aggregate()
    seeds = [s.seed for s in result.seeds]
    rows = [
        ("Screening recall", "screening_recall", "share of planted cases screening flags"),
        ("Screening precision", "screening_precision", "share of flagged transactions planted"),
        ("Correct policy", "correct_policy", "planted cases citing the planted clause"),
        ("Red flag accuracy", "red_flag_accuracy", "planted cases with the right red flag"),
        ("Planted confirmed", "planted_confirmed", "planted cases reported as findings"),
        ("Citation validity", "citation_validity", "findings whose every source exists"),
        ("False alarm rate", "false_alarm_rate", "unplanted cases reported as findings"),
        ("Review routing", "review_routing", "high-risk or rejected findings sent to a human"),
    ]
    lines = [
        f"# Evaluation: {result.llm} model",
        "",
        f"Seeds {', '.join(map(str, seeds))}; {result.config.n_invoices} invoices and "
        f"{result.config.n_expenses} expense claims per seed, "
        f"{result.config.cases_per_flag} planted cases per red flag.",
        "",
    ]
    if gate is not None:
        lines += [f"**Regression gate: {'PASSED' if gate.passed else 'FAILED'}**", ""]
        lines += [f"- ❌ {f}" for f in gate.failures]
        lines += [f"- ⚠️ {w}" for w in gate.warnings]
        if gate.failures or gate.warnings:
            lines.append("")
    lines += ["| Metric | " + " | ".join(f"seed {s}" for s in seeds) + " | worst | Meaning |",
              "|---|" + "---:|" * (len(seeds) + 1) + "---|"]
    for label, key, meaning in rows:
        vals = [_pct(s.metrics.get(key)) for s in result.seeds]
        worst = agg.get(key, {}).get("max" if key == "false_alarm_rate" else "min")
        lines.append(f"| {label} | " + " | ".join(vals) + f" | {_pct(worst)} | {meaning} |")
    lines += ["", "| Cost and speed | " + " | ".join(f"seed {s}" for s in seeds) + " |",
              "|---|" + "---:|" * len(seeds)]
    lines.append("| Cases investigated | " + " | ".join(
        str(s.metrics["cases"]) for s in result.seeds) + " |")
    lines.append("| Tokens per audit | " + " | ".join(
        f"{s.metrics['tokens_per_audit']:,}" for s in result.seeds) + " |")
    lines.append("| Seconds per audit | " + " | ".join(
        f"{s.metrics['seconds_per_audit']:.1f}" for s in result.seeds) + " |")
    if any(s.metrics.get("cost_eur_per_audit") is not None for s in result.seeds):
        lines.append("| EUR per audit (estimate) | " + " | ".join(
            f"{s.metrics['cost_eur_per_audit']:.4f}" for s in result.seeds) + " |")
    misses = [m for s in result.seeds for m in (f"seed {s.seed}: {x}" for x in s.misses)]
    if misses:
        lines += ["", "**Misses**", ""] + [f"- {m}" for m in misses]
    text = "\n".join(lines) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    return text
