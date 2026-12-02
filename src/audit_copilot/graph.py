"""LangGraph wiring: one graph per case.

    prepare -> supervisor -> investigator | policy | assessor -> ... -> finish
                                              assessor -> guardrails -> supervisor

The supervisor is an LLM that proposes the next step; code enforces the hard rules (no finding
without facts and clauses, a failed guardrail goes back to the assessor at most twice, a step
budget). Human review itself (pause and resume) is added in milestone 3; here every result is
marked with whether it needs review and why.
"""

from __future__ import annotations

import operator
import time
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from audit_copilot.agents import prompts
from audit_copilot.agents.runtime import render_input, run_agent
from audit_copilot.agents.schemas import (
    Case,
    Finding,
    InvestigationNotes,
    PolicyMatch,
    RouteDecision,
)
from audit_copilot.guardrails.input import (
    INJECTION_REPLACEMENT,
    SanitizeReport,
    looks_like_injection,
    sanitize,
)
from audit_copilot.guardrails.output import check_finding
from audit_copilot.llm.base import LLM
from audit_copilot.rag.index import PolicyIndex
from audit_copilot.tools.base import ToolBox
from audit_copilot.tools.policy import policy_tools
from audit_copilot.tools.sql import TransactionStore

MAX_ASSESS_ATTEMPTS = 2
MAX_VISITS = 2  # per specialist
MAX_STEPS = 12
REVIEW_CONFIDENCE = 0.7


class CaseState(TypedDict, total=False):
    case: dict[str, Any]
    transactions: list[dict[str, Any]]
    investigation: dict[str, Any] | None
    policy: dict[str, Any] | None
    clauses: list[dict[str, Any]]
    finding: dict[str, Any] | None
    guardrail: dict[str, Any] | None
    assess_attempts: int
    visits: dict[str, int]
    route: str
    steps: int
    needs_review: bool
    review_reasons: list[str]
    security_flags: Annotated[list[str], operator.add]
    trace: Annotated[list[dict[str, Any]], operator.add]


@dataclass
class Deps:
    llm: LLM
    store: TransactionStore
    index: PolicyIndex


def _event(node: str, started: float, **data: Any) -> list[dict[str, Any]]:
    return [{"node": node, "ms": round((time.perf_counter() - started) * 1000, 1), **data}]


def _usage(run) -> dict[str, int]:
    return {"prompt_tokens": run.usage.prompt_tokens,
            "completion_tokens": run.usage.completion_tokens}


def build_graph(deps: Deps, *, checkpointer=None):
    # ---------------- nodes ----------------

    def prepare(state: CaseState) -> dict:
        t0 = time.perf_counter()
        case = Case.model_validate(state["case"])
        report = SanitizeReport()
        txns = sanitize(deps.store.get_transactions(case.txn_ids), report)
        flags = [f"prompt_injection:{p}" for p in report.injections]
        # Screening reasons quote raw data (e.g. vendor names), so they are checked too.
        reasons = []
        for i, r in enumerate(case.reasons):
            if looks_like_injection(r):
                flags.append(f"prompt_injection:case.reasons[{i}]")
                r = INJECTION_REPLACEMENT
            reasons.append(sanitize(r, report))
        case = case.model_copy(update={"reasons": reasons})
        return {
            "case": case.model_dump(),
            "transactions": txns,
            "investigation": None,
            "policy": None,
            "clauses": [],
            "finding": None,
            "guardrail": None,
            "assess_attempts": 0,
            "visits": {},
            "steps": 0,
            "security_flags": flags,
            "trace": _event("prepare", t0, transactions=len(txns), masked=report.masked,
                            injections=report.injections),
        }

    def supervisor(state: CaseState) -> dict:
        t0 = time.perf_counter()
        visits = state.get("visits", {})
        g = state.get("guardrail")
        have = {
            "investigation": state.get("investigation") is not None,
            "policy": state.get("policy") is not None,
            "finding": state.get("finding") is not None,
        }
        steps = state.get("steps", 0) + 1
        context = {
            "case": state["case"],
            "have_investigation": have["investigation"],
            "have_policy": have["policy"],
            "have_finding": have["finding"],
            "guardrail_passed": None if g is None else g["passed"],
            "guardrail_problems": [] if g is None else g["problems"],
            "assess_attempts": state.get("assess_attempts", 0),
            "visits": visits,
        }
        run = run_agent(
            deps.llm,
            agent="supervisor",
            system=prompts.SUPERVISOR,
            user=render_input("Current state of the case:", context),
            response_model=RouteDecision,
            context=context,
        )
        decision: RouteDecision = run.output  # type: ignore[assignment]
        proposed = decision.next
        route, why = _enforce(proposed, have, g, state.get("assess_attempts", 0), visits, steps)
        return {
            "route": route,
            "steps": steps,
            "trace": _event("supervisor", t0, proposed=proposed, route=route,
                            reason=decision.reason, override=why, usage=_usage(run)),
        }

    def investigator(state: CaseState) -> dict:
        t0 = time.perf_counter()
        box = ToolBox(deps.store.tools())
        context = {"case": state["case"], "transactions": state["transactions"]}
        run = run_agent(
            deps.llm,
            agent="investigator",
            system=prompts.INVESTIGATOR,
            user=render_input("Investigate this case:", context),
            response_model=InvestigationNotes,
            context=context,
            toolbox=box,
        )
        return {
            "investigation": run.output.model_dump(),
            "visits": _visit(state, "investigator"),
            "security_flags": [f"prompt_injection:tool:{p}" for p in box.report.injections],
            "trace": _event("investigator", t0, tool_calls=run.tool_calls, turns=run.turns,
                            usage=_usage(run)),
        }

    def policy(state: CaseState) -> dict:
        t0 = time.perf_counter()
        box = ToolBox(policy_tools(deps.index))
        context = {
            "case": state["case"],
            "transactions": state["transactions"],
            "investigation": state.get("investigation"),
        }
        run = run_agent(
            deps.llm,
            agent="policy",
            system=prompts.POLICY,
            user=render_input("Find the governing policy clauses for this case:", context),
            response_model=PolicyMatch,
            context=context,
            toolbox=box,
        )
        match: PolicyMatch = run.output  # type: ignore[assignment]
        clauses = [
            {"clause_id": c.clause_id, "policy": c.policy_title, "text": c.text}
            for cid in match.clause_ids
            if (c := deps.index.get(cid)) is not None
        ]
        return {
            "policy": match.model_dump(),
            "clauses": clauses,
            "visits": _visit(state, "policy"),
            "trace": _event("policy", t0, tool_calls=run.tool_calls, turns=run.turns,
                            clause_ids=match.clause_ids, usage=_usage(run)),
        }

    def assessor(state: CaseState) -> dict:
        t0 = time.perf_counter()
        g = state.get("guardrail")
        context = {
            "case": state["case"],
            "transactions": state["transactions"],
            "investigation": state.get("investigation"),
            "clauses": state.get("clauses", []),
            "feedback": [] if g is None or g["passed"] else g["problems"],
        }
        title = "Write the finding for this case."
        if context["feedback"]:
            title += " Your previous draft was rejected; fix these problems."
        run = run_agent(
            deps.llm,
            agent="assessor",
            system=prompts.ASSESSOR,
            user=render_input(title, context),
            response_model=Finding,
            context=context,
        )
        return {
            "finding": run.output.model_dump(),
            "guardrail": None,
            "assess_attempts": state.get("assess_attempts", 0) + 1,
            "visits": _visit(state, "assessor"),
            "trace": _event("assessor", t0, usage=_usage(run)),
        }

    def guardrails(state: CaseState) -> dict:
        t0 = time.perf_counter()
        report = check_finding(
            Finding.model_validate(state["finding"]),
            case=Case.model_validate(state["case"]),
            index=deps.index,
            store=deps.store,
        )
        return {
            "guardrail": report.to_dict(),
            "trace": _event("guardrails", t0, passed=report.passed, problems=report.problems),
        }

    def finish(state: CaseState) -> dict:
        t0 = time.perf_counter()
        reasons: list[str] = []
        finding = state.get("finding")
        g = state.get("guardrail")
        if finding is None:
            reasons.append("no finding was produced")
        else:
            if g is None or not g["passed"]:
                reasons.append("guardrail rejected the finding: " +
                               "; ".join((g or {}).get("problems", ["not checked"])))
            if finding["is_finding"] and finding["risk_level"] == "high":
                reasons.append("high-risk finding")
            if finding["confidence"] < REVIEW_CONFIDENCE:
                reasons.append(f"low confidence ({finding['confidence']:.2f})")
        if state.get("security_flags"):
            reasons.append("possible prompt injection in the data")
        return {
            "needs_review": bool(reasons),
            "review_reasons": reasons,
            "trace": _event("finish", t0, needs_review=bool(reasons), reasons=reasons),
        }

    # ---------------- wiring ----------------

    g = StateGraph(CaseState)
    for name, fn in (
        ("prepare", prepare),
        ("supervisor", supervisor),
        ("investigator", investigator),
        ("policy", policy),
        ("assessor", assessor),
        ("guardrails", guardrails),
        ("finish", finish),
    ):
        g.add_node(name, fn)
    g.add_edge(START, "prepare")
    g.add_edge("prepare", "supervisor")
    g.add_conditional_edges(
        "supervisor",
        lambda s: s["route"],
        {"investigator": "investigator", "policy": "policy", "assessor": "assessor",
         "finish": "finish"},
    )
    g.add_edge("investigator", "supervisor")
    g.add_edge("policy", "supervisor")
    g.add_edge("assessor", "guardrails")
    g.add_edge("guardrails", "supervisor")
    g.add_edge("finish", END)
    return g.compile(checkpointer=checkpointer)


def _visit(state: CaseState, agent: str) -> dict[str, int]:
    visits = dict(state.get("visits", {}))
    visits[agent] = visits.get(agent, 0) + 1
    return visits


def _enforce(
    proposed: str,
    have: dict[str, bool],
    guardrail: dict | None,
    attempts: int,
    visits: dict[str, int],
    steps: int,
) -> tuple[str, str | None]:
    """Apply the hard rules to the supervisor's proposal. Returns (route, override reason)."""
    if steps > MAX_STEPS:
        return "finish", "step budget used up"
    if have["finding"] and guardrail is not None:
        if guardrail["passed"]:
            return "finish", None if proposed == "finish" else "finding accepted, finishing"
        if attempts >= MAX_ASSESS_ATTEMPTS:
            return "finish", "guardrail failed too often, sending to human review"
        if proposed != "assessor":
            return "assessor", "guardrail failed, assessor must revise"
        return "assessor", None

    missing = [a for a, k in (("investigator", "investigation"), ("policy", "policy"))
               if not have[k]]
    if proposed in ("assessor", "finish") and missing:
        return missing[0], f"{proposed} needs facts and clauses first"
    if proposed == "finish":
        return "assessor", "no finding yet"
    if proposed in ("investigator", "policy") and visits.get(proposed, 0) >= MAX_VISITS:
        alt = missing[0] if missing and missing[0] != proposed else "assessor"
        return alt, f"{proposed} already ran {MAX_VISITS} times"
    return proposed, None
