"""Human review in the graph itself: pause, then resume with approve, edit or reject."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from audit_copilot.agents.schemas import Citation, Finding, ReviewDecision
from audit_copilot.graph import Deps, build_graph
from audit_copilot.llm.fake import FakeLLM, ScriptedLLM


def _run(llm, store, index, case):
    graph = build_graph(Deps(llm, store, index), checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": case.case_id}, "recursion_limit": 60}
    out = graph.invoke({"case": case.model_dump()}, cfg)
    return graph, cfg, out


def _case(cases, rule):
    return next(c for c in cases if rule in c.rules)


def test_review_needs_a_checkpointer(store, index):
    with pytest.raises(ValueError):
        build_graph(Deps(FakeLLM(), store, index))


def test_high_risk_case_pauses_for_review(cases, store, index):
    graph, cfg, out = _run(FakeLLM(), store, index, _case(cases, "split_invoice"))
    assert "__interrupt__" in out
    payload = out["__interrupt__"][0].value
    assert payload["review_reasons"] == ["high-risk finding"]
    assert payload["finding"]["clause_refs"] if False else payload["finding"]["citations"]
    assert graph.get_state(cfg).next == ("human_review",)


@pytest.mark.parametrize("choice,status", [("approve", "approved"), ("reject", "rejected")])
def test_resume_with_decision(cases, store, index, choice, status):
    graph, cfg, _ = _run(FakeLLM(), store, index, _case(cases, "unknown_vendor"))
    decision = ReviewDecision(decision=choice, reviewer="A. Sharma", comment="checked")
    out = graph.invoke(Command(resume=decision.model_dump(mode="json")), cfg)
    assert out["status"] == status
    assert out["review"]["reviewer"] == "A. Sharma"
    assert graph.get_state(cfg).next == ()
    assert out["trace"][-2]["node"] == "human_review"


def test_edit_replaces_finding_and_rechecks_it(cases, store, index):
    case = _case(cases, "expense_over_cap")
    graph, cfg, out = _run(FakeLLM(), store, index, case)
    edited = Finding.model_validate(out["finding"]).model_copy(
        update={"risk_level": "medium", "rationale": "Hotel above cap; approved in advance "
                "by phone but not in writing, so TE-4.1 applies."}
    )
    edited.citations.append(Citation(kind="clause", ref="TE-4.1"))
    decision = ReviewDecision(decision="edit", reviewer="A. Sharma", finding=edited)
    out = graph.invoke(Command(resume=decision.model_dump(mode="json")), cfg)
    assert out["status"] == "edited"
    assert out["finding"]["risk_level"] == "medium"
    assert out["guardrail"]["passed"]


def test_confident_medium_risk_finding_is_accepted_without_review(cases, store, index):
    case = _case(cases, "duplicate_payment")
    finding = Finding(
        case_id=case.case_id, is_finding=True, red_flag="duplicate_payment", title="Duplicate",
        risk_level="medium", confidence=0.92, rationale="Paid twice; breaks PAY-4.1.",
        citations=[Citation(kind="clause", ref="PAY-4.1")]
        + [Citation(kind="transaction", ref=t) for t in case.txn_ids],
    )
    graph, cfg, out = _run(ScriptedLLM({"assessor": [finding]}), store, index, case)
    assert "__interrupt__" not in out
    assert out["status"] == "auto_accepted"
    assert "human_review" not in [e["node"] for e in out["trace"]]


def test_edit_without_finding_is_invalid():
    with pytest.raises(ValueError):
        ReviewDecision(decision="edit", reviewer="x")
    with pytest.raises(ValueError):
        ReviewDecision(decision="approve", reviewer="")
