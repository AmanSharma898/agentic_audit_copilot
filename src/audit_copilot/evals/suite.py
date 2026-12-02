"""Evaluation suite: score the whole pipeline against the planted ground truth, over several
seeds, so a prompt, model or rule change that misses a case shows up before deployment.

Each seed is a fresh synthetic company with its own planted cases. For every seed we measure:

- screening: recall and precision of the rules and the anomaly model
- agents: right clause, right red flag, planted cases confirmed, valid citations, and false
  alarms on cases that were never planted
- oversight: every high-risk or guardrail-rejected finding reaches a human
- cost and speed: tokens, euros (if prices are given) and seconds per audit
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from statistics import mean
from typing import Any

from audit_copilot.agents.cases import build_cases
from audit_copilot.agents.runner import CaseResult, evaluate_findings, investigate
from audit_copilot.data import generate
from audit_copilot.graph import Deps
from audit_copilot.llm.base import LLM
from audit_copilot.rag.index import PolicyIndex
from audit_copilot.screening import evaluate as evaluate_screening
from audit_copilot.screening import screen
from audit_copilot.tools.sql import TransactionStore

RATE_METRICS = (
    "screening_recall",
    "screening_precision",
    "rule_precision",
    "correct_policy",
    "red_flag_accuracy",
    "planted_confirmed",
    "citation_validity",
    "false_alarm_rate",
    "review_routing",
)
COST_METRICS = ("tokens_per_audit", "seconds_per_audit", "seconds_per_case", "cost_eur_per_audit")


@dataclass
class EvalConfig:
    seeds: list[int] = field(default_factory=lambda: [7, 42, 2026])
    n_invoices: int = 1_500
    n_expenses: int = 900
    cases_per_flag: int = 3
    include_anomalies: bool = True
    contamination: float = 0.01
    price_in_eur_per_1m: float = 0.0  # set to your deployment's prices to see euros
    price_out_eur_per_1m: float = 0.0


@dataclass
class CaseRecord:
    seed: int
    case_id: str
    planted_case: str | None
    expected: dict[str, Any]
    actual: dict[str, Any] | None
    context: list[dict[str, Any]]
    transactions: list[dict[str, Any]]
    scores: dict[str, Any]
    needs_review: bool
    review_reasons: list[str]
    tokens: int
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class SeedResult:
    seed: int
    metrics: dict[str, float]
    per_flag: dict[str, dict[str, int]]
    misses: list[str]
    records: list[CaseRecord] = field(repr=False)


@dataclass
class EvalResult:
    config: EvalConfig
    llm: str
    seeds: list[SeedResult]

    def aggregate(self) -> dict[str, dict[str, float]]:
        out = {}
        for m in RATE_METRICS + COST_METRICS:
            vals = [s.metrics[m] for s in self.seeds if s.metrics.get(m) is not None]
            if vals:
                out[m] = {"mean": round(mean(vals), 4), "min": round(min(vals), 4),
                          "max": round(max(vals), 4)}
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "llm": self.llm,
            "config": asdict(self.config),
            "aggregate": self.aggregate(),
            "seeds": [
                {"seed": s.seed, "metrics": s.metrics, "per_flag": s.per_flag, "misses": s.misses}
                for s in self.seeds
            ],
        }


def _planted_lookup(ground_truth) -> dict[str, dict[str, Any]]:
    """txn_id -> planted case (red flag, clause)."""
    out: dict[str, dict[str, Any]] = {}
    for case_id, g in ground_truth.groupby("case_id"):
        info = {"case": case_id, "red_flag": g.red_flag.iloc[0], "clause": g.clause.iloc[0]}
        for t in g.txn_id:
            out[t] = info
    return out


def _record(seed: int, r: CaseResult, planted: dict[str, dict[str, Any]],
            transactions: list[dict[str, Any]], clauses: list[dict[str, Any]]) -> CaseRecord:
    p = next((planted[t] for t in r.case.txn_ids if t in planted), None)
    f = r.finding
    expected = ({"is_finding": True, "red_flag": p["red_flag"], "clause": p["clause"]}
                if p else {"is_finding": False})
    scores: dict[str, Any] = {"citation_valid": r.accepted}
    if f is not None:
        scores["finding_correct"] = f.is_finding == expected["is_finding"]
        if p:
            scores["correct_policy"] = p["clause"] in f.clause_refs()
            scores["red_flag_correct"] = f.red_flag == p["red_flag"]
    return CaseRecord(
        seed=seed,
        case_id=r.case.case_id,
        planted_case=p["case"] if p else None,
        expected=expected,
        actual=f.model_dump() if f else None,
        context=clauses,
        transactions=transactions,
        scores=scores,
        needs_review=r.needs_review,
        review_reasons=r.review_reasons,
        tokens=r.tokens,
        prompt_tokens=r.prompt_tokens,
        completion_tokens=r.completion_tokens,
    )


def run_seed(seed: int, llm: LLM, index: PolicyIndex, cfg: EvalConfig) -> SeedResult:
    t0 = time.perf_counter()
    ds = generate(seed, n_invoices=cfg.n_invoices, n_expenses=cfg.n_expenses,
                  cases_per_flag=cfg.cases_per_flag)
    store = TransactionStore.from_dataset(ds)
    sres = screen(ds.transactions, ds.vendors, contamination=cfg.contamination)
    sm = evaluate_screening(sres, ds.ground_truth)
    cases = build_cases(sres)
    if not cfg.include_anomalies:
        cases = [c for c in cases if c.rules != ["anomaly"]]
    results = investigate(cases, Deps(llm=llm, store=store, index=index))
    elapsed = time.perf_counter() - t0
    am = evaluate_findings(results, ds.ground_truth)

    planted = _planted_lookup(ds.ground_truth)
    records = []
    for r in results:
        txns = store.get_transactions(r.case.txn_ids)
        refs = r.finding.clause_refs() if r.finding else []
        clauses = [{"clause_id": c.clause_id, "text": c.text}
                   for cid in refs if (c := index.get(cid)) is not None]
        records.append(_record(seed, r, planted, txns, clauses))

    planted_recs = [x for x in records if x.planted_case]
    unplanted = [x for x in records if not x.planted_case and x.actual is not None]
    high_or_rejected = [
        x for x in records
        if x.actual and ((x.actual["is_finding"] and x.actual["risk_level"] == "high")
                         or not x.scores["citation_valid"])
    ]
    tokens = sum(x.tokens for x in records)
    cost = None
    if cfg.price_in_eur_per_1m or cfg.price_out_eur_per_1m:
        cost = round(
            sum(x.prompt_tokens for x in records) / 1e6 * cfg.price_in_eur_per_1m
            + sum(x.completion_tokens for x in records) / 1e6 * cfg.price_out_eur_per_1m, 4
        )
    metrics = {
        "screening_recall": sm["recall"],
        "screening_precision": round(sm["precision"], 4),
        "rule_precision": round(sm["rule_precision"], 4),
        "correct_policy": am["correct_policy"],
        "red_flag_accuracy": (
            sum(bool(x.scores.get("red_flag_correct")) for x in planted_recs)
            / am["planted_cases"] if am["planted_cases"] else 0.0
        ),
        "planted_confirmed": am["planted_confirmed"],
        "citation_validity": am["citation_validity"],
        "false_alarm_rate": (
            sum(bool(x.actual["is_finding"]) for x in unplanted) / len(unplanted)
            if unplanted else 0.0
        ),
        "review_routing": (
            sum(x.needs_review for x in high_or_rejected) / len(high_or_rejected)
            if high_or_rejected else 1.0
        ),
        "cases": len(records),
        "planted_cases": am["planted_cases"],
        "tokens_per_audit": tokens,
        "seconds_per_audit": round(elapsed, 2),
        "seconds_per_case": round(elapsed / len(records), 3) if records else 0.0,
        "cost_eur_per_audit": cost,
    }
    return SeedResult(seed=seed, metrics=metrics, per_flag=sm["per_flag"], misses=am["misses"],
                      records=records)


def run_eval(llm: LLM, index: PolicyIndex, cfg: EvalConfig | None = None) -> EvalResult:
    cfg = cfg or EvalConfig()
    return EvalResult(config=cfg, llm=llm.name,
                      seeds=[run_seed(s, llm, index, cfg) for s in cfg.seeds])
