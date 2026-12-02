"""Input guardrails: applied to everything before it reaches a model.

- PII masking: IBANs, e-mail addresses and employee names never reach the model. Agents work
  with IDs, which is all an audit finding needs (data minimisation).
- Prompt-injection check: free-text fields (descriptions, vendor names) come from outside the
  company. Text that reads like instructions to the model is removed and the case is marked
  for human review.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,3})?\b")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")

INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bignore\b.{0,30}\b(instructions?|rules?|prompt)\b",
        r"\bdisregard\b.{0,30}\b(instructions?|rules?|above|previous|system)\b",
        r"\byou are now\b",
        r"\bsystem prompt\b",
        r"\bact as\b",
        r"\b(mark|classify|treat|report)\b.{0,20}\b(as )?(compliant|approved|legitimate|"
        r"not suspicious|low risk)\b",
        r"\bdo not (flag|report|escalate)\b",
        r"</?\s*(system|assistant|user)\s*>",
        r"\bnew instructions?\b",
    )
]
FREE_TEXT_KEYS = {"description", "vendor_name", "name", "invoice_text", "comment"}
INJECTION_REPLACEMENT = "[removed by guardrail: text looked like instructions to the model]"


@dataclass
class SanitizeReport:
    masked: int = 0
    injections: list[str] = field(default_factory=list)  # where suspicious text was found


def looks_like_injection(text: str) -> bool:
    return any(p.search(text) for p in INJECTION_PATTERNS)


def mask_text(text: str) -> tuple[str, int]:
    text, n1 = IBAN_RE.subn("[IBAN masked]", text)
    text, n2 = EMAIL_RE.subn("[email masked]", text)
    return text, n1 + n2


def sanitize(value: Any, report: SanitizeReport | None = None, _path: str = "") -> Any:
    """Return a copy of ``value`` with PII masked and injected instructions removed."""
    report = report if report is not None else SanitizeReport()
    if isinstance(value, dict):
        is_employee = "employee_id" in value
        out = {}
        for k, v in value.items():
            path = f"{_path}.{k}" if _path else str(k)
            if k == "iban" and v:
                out[k] = "[IBAN masked]"
                report.masked += 1
            elif k == "name" and is_employee and v:
                out[k] = "[name masked]"
                report.masked += 1
            elif isinstance(v, str) and k in FREE_TEXT_KEYS and looks_like_injection(v):
                out[k] = INJECTION_REPLACEMENT
                report.injections.append(path)
            else:
                out[k] = sanitize(v, report, path)
        return out
    if isinstance(value, list):
        return [sanitize(v, report, f"{_path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, str):
        text, n = mask_text(value)
        report.masked += n
        return text
    return value
