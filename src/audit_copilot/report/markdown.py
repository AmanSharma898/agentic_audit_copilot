"""Markdown audit report (Jinja2)."""

from __future__ import annotations

from jinja2 import Environment

from audit_copilot.report.builder import ReportData

TEMPLATE = """\
# Audit report: {{ d.company }}
{% if d.draft %}
> **DRAFT.** {{ d.pending|length }} case(s) still await review; this report is not final.
{% endif %}
| | |
|---|---|
| Audit run | {{ d.run_id }} |
| Period audited | {{ d.period[0] }} to {{ d.period[1] }} |
| Generated | {{ d.generated_at }} |
| Model | {{ d.model }} |
| Transactions screened | {{ d.screening.get("transactions", "n/a") }} |
| Cases investigated | {{ d.summary.cases }} |

## 1. Summary

**{{ d.summary.findings }} finding(s)**: {{ d.summary.by_risk.high }} high, \
{{ d.summary.by_risk.medium }} medium, {{ d.summary.by_risk.low }} low risk. \
Transactions involved in findings total \
**EUR {{ d.summary.amount_at_issue_eur | eur }}**.

{% if d.summary.by_red_flag %}| Red flag | Findings |
|---|---|
{% for k, v in d.summary.by_red_flag.items() %}| {{ k }} | {{ v }} |
{% endfor %}{% endif %}
Human oversight: {{ d.summary.reviewed.approved }} approved, \
{{ d.summary.reviewed.edited }} edited and \
{{ d.summary.reviewed.rejected }} rejected by a reviewer; \
{{ d.summary.reviewed.auto_accepted }} accepted without review; \
{{ d.summary.reviewed.awaiting_review }} awaiting review.

## 2. Findings
{% for f in d.findings %}
### {{ loop.index }}. {{ f.title }} ({{ f.case_id }})

**Risk:** {{ f.risk_level }} · **Red flag:** {{ f.red_flag_label }} · \
**Confidence:** {{ "%.0f"|format((f.confidence or 0) * 100) }}% · **Status:** {{ f.status_label }}

{{ f.rationale }}

**Policy basis**
{% for c in f.clauses %}
- **{{ c.clause_id }}** ({{ c.policy }}): {{ c.text | replace("\n", " ") }}
{%- endfor %}

**Transactions**

| ID | Date | Type | Amount (EUR) | Counterparty | Requested by | Approved by | Approved at |
|---|---|---|---:|---|---|---|---|
{% for t in f.transactions %}| {{ t.txn_id }} | {{ t.date }} | {{ t.kind }} | \
{{ t.amount_eur | eur }} | {{ t.counterparty }} | {{ t.requester }} | {{ t.approver }} | \
{{ t.approved_at }} |
{% endfor %}{% if f.review %}
**Review:** {{ f.review.decision }} by {{ f.review.reviewer }} on {{ f.review.reviewed_at }}\
{% if f.review.comment %}: "{{ f.review.comment }}"{% endif %}
{% elif f.review_reasons %}
*Accepted without review.*
{% endif %}
{% else %}
No findings.
{% endfor %}
{% if d.pending %}
## Awaiting review

| Case | Red flag | Risk | Why it needs review |
|---|---|---|---|
{% for f in d.pending %}| {{ f.case_id }} | {{ f.red_flag_label }} | {{ f.risk_level }} | \
{{ f.review_reasons | join("; ") }} |
{% endfor %}{% endif %}
## 3. Cases cleared

Cases screening flagged where the investigation found no policy breach.
{% if d.cleared %}
| Case | Transactions | Reason | Status |
|---|---|---|---|
{% for f in d.cleared %}| {{ f.case_id }} | \
{{ f.transactions | map(attribute="txn_id") | join(", ") }} | {{ f.rationale }} | \
{{ f.status_label }} |
{% endfor %}{% else %}
None.
{% endif %}
## 4. Findings rejected by a reviewer
{% if d.rejected %}
| Case | Proposed finding | Reviewer | Comment |
|---|---|---|---|
{% for f in d.rejected %}| {{ f.case_id }} | {{ f.title }} | {{ f.review.reviewer }} | \
{{ f.review.comment or "-" }} |
{% endfor %}{% else %}
None.
{% endif %}{% if d.failed %}
## Cases where the investigation failed

{% for f in d.failed %}- {{ f.case_id }}: {{ f.rationale }}
{% endfor %}{% endif %}
## 5. Method and controls

- **Screening:** six deterministic rules, each tied to a policy clause, plus an anomaly model \
(Isolation Forest). Only flagged transactions are investigated.
- **Investigation:** LangGraph multi-agent system: a supervisor routes each case to an \
investigator (database tools), a policy agent (hybrid search over the internal policies) and an \
assessor that writes the finding.
- **Guardrails:** personal data is masked and suspected prompt injections are removed before \
any model call; a finding is accepted only if every cited clause and transaction exists.
- **Human oversight:** high-risk, low-confidence, guardrail-rejected and possibly manipulated \
cases pause until an auditor approves, edits or rejects them.
- **Record keeping:** every model call, tool call, verdict and review decision is in a \
hash-chained decision log ({{ d.integrity.entries }} entries; integrity check \
{{ "passed" if d.integrity.ok else "FAILED at entry " ~ d.integrity.broken_at }}).
- The EU AI Act does not list fraud detection as high-risk (Annex III); these controls apply its \
high-risk requirements (Art. 12 to 15) voluntarily.

*All company data in this report is synthetic.*
"""

_env = Environment(trim_blocks=False, lstrip_blocks=False, keep_trailing_newline=True,
                   autoescape=False)
_env.filters["eur"] = lambda x: f"{float(x):,.2f}"
_template = _env.from_string(TEMPLATE)


def render_markdown(data: ReportData) -> str:
    return _template.render(d=data)
