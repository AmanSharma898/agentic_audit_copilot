"""Structured outputs of the agents (validated with Pydantic)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

RiskLevel = Literal["low", "medium", "high"]


class Case(BaseModel):
    """One unit of work for the agents: transactions screening grouped together."""

    case_id: str
    txn_ids: list[str]
    rules: list[str]  # screening rules that fired, or ["anomaly"]
    suggested_clauses: list[str] = []
    reasons: list[str] = []
    severity: RiskLevel = "low"
    anomaly_score: float | None = None


class RouteDecision(BaseModel):
    next: Literal["investigator", "policy", "assessor", "finish"]
    reason: str


class Fact(BaseModel):
    statement: str
    txn_ids: list[str] = Field(default_factory=list, description="transactions that show it")


class InvestigationNotes(BaseModel):
    summary: str
    facts: list[Fact]
    related_txn_ids: list[str] = Field(
        default_factory=list, description="other transactions relevant to the case"
    )


class PolicyMatch(BaseModel):
    clause_ids: list[str] = Field(description="governing clauses, most relevant first")
    rationale: str


class Citation(BaseModel):
    kind: Literal["clause", "transaction"]
    ref: str = Field(description="a clause ID such as PAY-3.1, or a transaction ID such as T00042")


class Finding(BaseModel):
    case_id: str
    is_finding: bool = Field(description="false if the case is explained and breaks no policy")
    red_flag: str
    title: str
    risk_level: RiskLevel
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    citations: list[Citation]

    def clause_refs(self) -> list[str]:
        return [c.ref for c in self.citations if c.kind == "clause"]

    def txn_refs(self) -> list[str]:
        return [c.ref for c in self.citations if c.kind == "transaction"]


ReviewChoice = Literal["approve", "edit", "reject"]
CaseStatus = Literal["auto_accepted", "awaiting_review", "approved", "edited", "rejected"]


class ReviewDecision(BaseModel):
    """An auditor's decision on a finding that paused for review."""

    decision: ReviewChoice
    reviewer: str = Field(min_length=1, max_length=100)
    comment: str = Field(default="", max_length=2_000)
    finding: Finding | None = Field(default=None, description="the corrected finding, for edit")
    reviewed_at: str | None = None

    @model_validator(mode="after")
    def _edit_needs_finding(self) -> ReviewDecision:
        if self.decision == "edit" and self.finding is None:
            raise ValueError("an edit must include the corrected finding")
        if self.decision != "edit" and self.finding is not None:
            raise ValueError("only an edit may include a finding")
        return self
