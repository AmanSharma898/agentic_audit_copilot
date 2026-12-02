"""Offline models for tests, CI and local runs without an Azure account.

``FakeLLM`` behaves like a careful model: it calls the same tools, reads their results and
returns valid structured answers built from them, so the whole graph runs end to end with no
network. ``ScriptedLLM`` replays fixed answers per agent, to test edge cases such as an
invented citation or a schema error.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from audit_copilot.agents.schemas import (
    Citation,
    Fact,
    Finding,
    InvestigationNotes,
    PolicyMatch,
    RouteDecision,
)
from audit_copilot.llm.base import LLM, ChatRequest, ChatResponse, ToolCall, Usage

TITLES = {
    "split_invoice": "Purchase split into invoices below the approval limit",
    "duplicate_payment": "Duplicate payment to a vendor",
    "unknown_vendor": "Payment to a vendor outside the vendor master data",
    "self_approval": "Payment approved by its own requester",
    "round_amount_high_risk": "Round-sum payment to a high-risk jurisdiction",
    "expense_over_cap": "Expense claim above the policy cap",
    "anomaly": "Unusual transaction without an identified policy breach",
}


def _estimate_usage(req: ChatRequest, answer: str) -> Usage:
    prompt = len(req.system) + sum(len(m.content) for m in req.messages)
    return Usage(prompt // 4, max(1, len(answer) // 4))


def _tool_results(req: ChatRequest) -> dict[str, list[tuple[dict, Any]]]:
    """Map tool name -> [(arguments, parsed result)] from the conversation so far."""
    args_by_id: dict[str, dict] = {}
    for m in req.messages:
        for tc in m.tool_calls:
            args_by_id[tc.id] = tc.arguments
    out: dict[str, list[tuple[dict, Any]]] = defaultdict(list)
    for m in req.messages:
        if m.role == "tool" and m.name:
            out[m.name].append((args_by_id.get(m.tool_call_id or "", {}), json.loads(m.content)))
    return out


def _first_sentence(text: str) -> str:
    return re.split(r"\.\s", text)[0].rstrip(".")


def _eur(x: float) -> str:
    return f"EUR {x:,.2f}"


class FakeLLM:
    name = "fake"

    def chat(self, request: ChatRequest) -> ChatResponse:
        handler = getattr(self, f"_{request.agent}", None)
        if handler is None:
            raise ValueError(f"FakeLLM has no behaviour for agent {request.agent!r}")
        resp: ChatResponse = handler(request)
        answer = resp.parsed.model_dump_json() if resp.parsed else json.dumps(
            [tc.arguments for tc in resp.tool_calls]
        )
        resp.usage = _estimate_usage(request, answer)
        return resp

    # ---------------- supervisor ----------------

    def _supervisor(self, req: ChatRequest) -> ChatResponse:
        c = req.context
        if c.get("guardrail_passed") is True:
            nxt, why = "finish", "the finding passed the guardrail"
        elif c.get("have_finding"):
            nxt, why = "assessor", "the finding was rejected and must be revised"
        elif not c.get("have_investigation"):
            nxt, why = "investigator", "facts are needed first"
        elif not c.get("have_policy"):
            nxt, why = "policy", "the governing clause is not known yet"
        else:
            nxt, why = "assessor", "facts and clauses are available"
        return ChatResponse(parsed=RouteDecision(next=nxt, reason=why))

    # ---------------- investigator ----------------

    def _investigator(self, req: ChatRequest) -> ChatResponse:
        txns: list[dict] = req.context["transactions"]
        results = _tool_results(req)
        if not results and req.tools:
            calls: list[ToolCall] = []
            vendors = list(dict.fromkeys(t["vendor_id"] for t in txns if t.get("vendor_id")))
            people = list(dict.fromkeys(t["requester_id"] for t in txns))
            for v in vendors[:2]:
                calls.append(ToolCall(f"call_{len(calls) + 1}", "get_vendor", {"vendor_id": v}))
            for p in people[:2]:
                calls.append(
                    ToolCall(f"call_{len(calls) + 1}", "get_employee", {"employee_id": p})
                )
            if vendors:
                calls.append(ToolCall(f"call_{len(calls) + 1}", "query_transactions",
                                      {"vendor_id": vendors[0], "limit": 10}))
            elif people:
                calls.append(ToolCall(f"call_{len(calls) + 1}", "query_transactions",
                                      {"requester_id": people[0], "txn_type": "expense",
                                       "limit": 10}))
            return ChatResponse(tool_calls=calls)

        case_ids = [t["txn_id"] for t in txns]
        facts: list[Fact] = []
        for t in txns:
            what = (f"from vendor {t['vendor_id']}" if t.get("vendor_id")
                    else f"{t.get('expense_category')} expense")
            nights = f" for {t['nights']} nights" if t.get("nights") else ""
            facts.append(Fact(
                statement=f"{t['txn_id']}: {t['txn_type']} of {_eur(t['amount_eur'])} {what}"
                f"{nights}, booked {t['booked_at'][:10]}, requested by {t['requester_id']}, "
                f"approved by {t['approver_id']} at {t['approved_at'][:16].replace('T', ' ')}",
                txn_ids=[t["txn_id"]],
            ))
            if t["requester_id"] == t["approver_id"]:
                facts.append(Fact(statement=f"{t['txn_id']} was approved by its own requester "
                                  f"{t['requester_id']}", txn_ids=[t["txn_id"]]))
        for _, v in results.get("get_vendor", []):
            vid = v["vendor_id"]
            ids = [t["txn_id"] for t in txns if t.get("vendor_id") == vid]
            if not v["in_master_data"]:
                facts.append(Fact(statement=f"Vendor {vid} is not in the vendor master data",
                                  txn_ids=ids))
            else:
                a = v["activity"]
                facts.append(Fact(
                    statement=f"Vendor {vid} is registered ({v['country']}, {v['category']}) "
                    f"with {a['transactions']} transactions totalling "
                    f"{_eur(a['total_amount_eur'])}",
                    txn_ids=ids,
                ))
        for _, e in results.get("get_employee", []):
            if e.get("found"):
                facts.append(Fact(
                    statement=f"{e['employee_id']} is a {e['role']} in {e['department']} "
                    f"(approval limit {e['approval_limit_eur']}); {e['self_approved_count']} "
                    f"self-approved payments",
                    txn_ids=[t["txn_id"] for t in txns if t["requester_id"] == e["employee_id"]],
                ))
        related: list[str] = []
        for _, q in results.get("query_transactions", []):
            related += [r["txn_id"] for r in q["transactions"] if r["txn_id"] not in case_ids]
        summary = f"{len(txns)} transaction(s) examined; " + "; ".join(
            f.statement for f in facts[len(txns):][:2]
        )
        return ChatResponse(parsed=InvestigationNotes(
            summary=summary, facts=facts, related_txn_ids=related[:5]
        ))

    # ---------------- policy ----------------

    def _policy(self, req: ChatRequest) -> ChatResponse:
        case = req.context["case"]
        results = _tool_results(req)
        if not results and req.tools:
            calls = [ToolCall(f"call_{i}", "get_clause", {"clause_id": c})
                     for i, c in enumerate(case["suggested_clauses"], start=1)]
            if case["rules"] == ["anomaly"]:
                t = req.context["transactions"][0]
                subject = t.get("expense_category") or "invoice payment"
                query = f"{subject} approval amount limit"
            else:
                query = " ; ".join(case["reasons"])
            calls.append(ToolCall(f"call_{len(calls) + 1}", "search_policies",
                                  {"query": query, "k": 4}))
            return ChatResponse(tool_calls=calls)

        verified = [r["clause_id"] for _, r in results.get("get_clause", []) if r.get("found")]
        hits = [h["clause_id"] for _, hs in results.get("search_policies", []) for h in hs]
        clause_ids = verified or hits[:1]
        why = (f"Screening suggested {', '.join(verified)}; verified against the policy text."
               if verified else f"Best match from policy search: {', '.join(hits[:1])}.")
        return ChatResponse(parsed=PolicyMatch(clause_ids=clause_ids, rationale=why))

    # ---------------- assessor ----------------

    def _assessor(self, req: ChatRequest) -> ChatResponse:
        c = req.context
        case = c["case"]
        is_finding = case["rules"] != ["anomaly"]
        red_flag = next((r for r in case["rules"] if r != "anomaly"), "anomaly")
        clauses = c.get("clauses", [])
        if is_finding:
            rules_text = "; ".join(
                f"{cl['clause_id']} ({_first_sentence(cl['text'])})" for cl in clauses
            )
            rationale = (
                ". ".join(r[0].upper() + r[1:] for r in case["reasons"])
                + f". This breaches {rules_text}."
            )
            risk, confidence = case["severity"], 0.9
        else:
            rationale = (
                f"The anomaly model rated {', '.join(case['txn_ids'])} as unusual (score "
                f"{case['anomaly_score']}). The facts gathered do not show a breach of a "
                "specific policy clause; an auditor should confirm."
            )
            risk, confidence = "low", 0.55
        cited_clauses = clauses if is_finding else []
        citations = [Citation(kind="clause", ref=cl["clause_id"]) for cl in cited_clauses] + [
            Citation(kind="transaction", ref=t) for t in case["txn_ids"]
        ]
        return ChatResponse(parsed=Finding(
            case_id=case["case_id"],
            is_finding=is_finding,
            red_flag=red_flag,
            title=TITLES.get(red_flag, red_flag),
            risk_level=risk,
            confidence=confidence,
            rationale=rationale,
            citations=citations,
        ))


Scripted = ChatResponse | BaseModel | Exception | Callable[[ChatRequest], ChatResponse]


class ScriptedLLM:
    """Replays queued answers per agent; anything not scripted goes to ``fallback``."""

    name = "scripted"

    def __init__(self, script: dict[str, list[Scripted]], fallback: LLM | None = None) -> None:
        self.script = {k: list(v) for k, v in script.items()}
        self.fallback = fallback or FakeLLM()
        self.requests: list[ChatRequest] = []

    def chat(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        queue = self.script.get(request.agent)
        if not queue:
            return self.fallback.chat(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, BaseModel):
            return ChatResponse(parsed=item)
        if isinstance(item, ChatResponse):
            return item
        return item(request)
