"""Output guardrail: a finding is only accepted if every source it names really exists.

Invented citations are the biggest risk of using an LLM in audit work, so this check is a
hard rule: a finding that fails it goes back to the assessor, and if it still fails it is
sent to a human instead of into the report.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from audit_copilot.agents.schemas import Case, Finding
from audit_copilot.guardrails.input import EMAIL_RE, IBAN_RE

if TYPE_CHECKING:
    from audit_copilot.rag.index import PolicyIndex
    from audit_copilot.tools.sql import TransactionStore

CLAUSE_IN_TEXT_RE = re.compile(r"\b(?:PAY|PROC|TE)-(?:\d+\.\d+|ANNEX-[A-Z])\b")
TXN_IN_TEXT_RE = re.compile(r"\bT\d{5}\b")


@dataclass
class GuardrailReport:
    passed: bool
    problems: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"passed": self.passed, "problems": list(self.problems)}


def check_finding(
    finding: Finding, *, case: Case, index: PolicyIndex, store: TransactionStore
) -> GuardrailReport:
    problems: list[str] = []

    if finding.case_id != case.case_id:
        problems.append(f"finding is for case {finding.case_id}, expected {case.case_id}")

    clauses = finding.clause_refs() + CLAUSE_IN_TEXT_RE.findall(finding.rationale)
    for ref in dict.fromkeys(clauses):
        if not index.has(ref):
            problems.append(f"cited clause {ref} does not exist in the policies")

    txns = finding.txn_refs() + TXN_IN_TEXT_RE.findall(finding.rationale)
    existing = store.existing_txn_ids(txns)
    for ref in dict.fromkeys(txns):
        if ref not in existing:
            problems.append(f"cited transaction {ref} does not exist")

    if finding.is_finding and not finding.clause_refs():
        problems.append("a finding must cite at least one policy clause")
    if not set(finding.txn_refs()) & set(case.txn_ids):
        problems.append("the finding must cite at least one of the case's own transactions")

    if IBAN_RE.search(finding.rationale) or EMAIL_RE.search(finding.rationale):
        problems.append("rationale contains personal data (IBAN or e-mail)")

    return GuardrailReport(passed=not problems, problems=problems)
