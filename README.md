# Agentic Audit Copilot

A multi-agent system (LangGraph, RAG) that flags suspicious company transactions, justifies each flag against internal policies, and writes an audit-ready report with sources. It is built to run as a FastAPI service in Docker on Azure, with CI/CD, monitoring, guardrails and human-in-the-loop review aligned with the EU AI Act.

All data is synthetic. The company, **Nordwind Industrietechnik GmbH**, and its three internal policies are fictional.

## Status

| Milestone | Content | State |
|---|---|---|
| 1. Skeleton | Data generator with planted red flags, policies, screening rules + anomaly model, CI | ✅ done |
| 2. Agents | LangGraph supervisor, investigator, policy RAG, assessor, guardrails, fake-LLM tests | ✅ done |
| 3. Review and reports | Interrupt and resume, FastAPI endpoints, PDF report, decision log | ✅ this release |
| 4. Evaluation | Ground-truth metrics and the LLM Eval Agent regression suite in CI | planned |
| 5. Azure | Docker image, Bicep, deploy pipeline, Application Insights dashboard | planned |

## How it works

1. **Data generator** creates employees with a reporting line and approval limits, a vendor master list, about 2,400 invoices and expense claims for one year, and 18 planted suspicious cases. The planted cases are saved as `ground_truth` and are what everything is scored against.
2. **Screening** runs six deterministic rules, each citing the policy clause it enforces, plus an Isolation Forest anomaly score for what no rule describes. The agents only investigate these candidates.

3. **Cases**: flags that share a transaction become one case; anomaly-only transactions become their own cases.
4. **Agents** (LangGraph, one graph per case) investigate each case:

```mermaid
flowchart LR
    P[prepare<br/>mask PII, check injection] --> S{supervisor}
    S -->|facts| I[investigator<br/>SQL tools]
    S -->|clauses| R[policy agent<br/>hybrid RAG]
    S -->|write| A[assessor<br/>structured finding]
    I --> S
    R --> S
    A --> G[guardrails<br/>every citation must exist] --> S
    S -->|accepted or out of retries| F[finish<br/>needs human review?]
    F -->|yes| H[human_review<br/>pause until an auditor decides]
    F -->|no| Z[finalize]
    H --> Z
```

| Agent | Job | Tools |
|---|---|---|
| Supervisor | Proposes the next step; code enforces the hard rules (no finding without facts and clauses, at most two assessor attempts, a step budget) | none |
| Investigator | Establishes facts, each tied to transaction IDs | `query_transactions`, `get_vendor`, `get_employee` |
| Policy agent | Finds and verifies the governing clauses | `search_policies` (BM25 + vectors, rank fusion), `get_clause` |
| Assessor | Writes the finding: red flag, risk, confidence, rationale, citations | none (Pydantic schema) |

**Guardrails.** Before anything reaches the model, IBANs, e-mail addresses and employee names are masked, and free text that reads like instructions to the model is removed and the case flagged. After the assessor, every cited clause and transaction ID must exist; a rejected finding goes back once with the problems listed, then to a human.

**Human review.** A case pauses for an auditor if the finding is high risk, confidence is below 0.7, the guardrail rejected it, or the data contained a possible prompt injection. The pause is a LangGraph interrupt with SQLite checkpoints, so paused cases survive a restart. The auditor approves, edits or rejects the finding. An edited finding must pass the citation guardrail again, and a finding that failed the guardrail cannot be approved as is. Confident medium- and low-risk findings are accepted without review.

5. **Report**: once every paused case is decided, the audit report is available as Markdown, PDF or JSON. Findings are sorted by risk; each one has its rationale, the full text of the policy clauses it relies on, a table of the transactions involved, and the reviewer's decision. Cleared and rejected cases and the method are listed too. A draft is available while reviews are still open.

6. **Decision log**: every model call (prompt and answer), tool call, guardrail verdict and reviewer decision is written to an append-only log. Each entry carries the hash of the one before it, so any later change or deletion is detected. This is the record keeping of EU AI Act Art. 12, applied voluntarily.

**Models.** Production uses **Azure OpenAI** (`--llm azure`, settings in `.env.example`). Tests, CI and local runs use an offline fake model that calls the same tools and returns valid structured answers, plus a scripted model for edge cases (invented citations, schema errors, a supervisor trying to skip steps).

| Red flag | Rule | Clause |
|---|---|---|
| Split invoices | Several invoices, one vendor and requester, within 10 days, each just below EUR 5,000, together above it | PROC-4.2 |
| Duplicate payment | Same vendor and amount within 30 days | PAY-4.1 |
| Unknown vendor | Vendor not in the master data | PROC-2.1 |
| Self-approval | Requester approved their own payment (aggravated outside 07:00–19:00 or on weekends) | PAY-3.1, PAY-3.2 |
| Round sum to high-risk country | Whole multiple of EUR 1,000 to a vendor in an Annex A jurisdiction | PAY-5.2 |
| Expense above cap | Meals > EUR 60, hotel > EUR 180 per night, taxi > EUR 80 | TE-3.1 to TE-3.3 |

Limits live in `src/audit_copilot/config.py`. A test checks that every clause the code cites, and every limit it uses, is actually written in `policies/`, so the code and the policy text cannot drift apart.

Current result on the default dataset (seed 42), offline fake model:

```
Screening:  18/18 planted cases detected (recall 100%), rules flag no false positives
Agents:     41 cases investigated; 18/18 planted cases cite the correct clause;
            100% of findings pass the citation guardrail
```

The fake model shows the pipeline and guardrails work; the real quality test of the agents is with Azure OpenAI and the evaluation suite in milestone 4.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

audit-copilot generate --out data            # synthetic data -> data/audit.db + CSVs
audit-copilot screen --db data/audit.db --evaluate
audit-copilot investigate --db data/audit.db --evaluate             # offline fake model
audit-copilot investigate --db data/audit.db --llm azure --limit 5  # needs .env with Azure

pytest
ruff check .
```

## API

```bash
audit-copilot serve            # http://127.0.0.1:8000/docs for interactive docs
```

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/audits` | Start an audit (runs in the background); body `{"limit": 10, "rules_only": false}` |
| `GET` | `/audits`, `/audits/{id}` | Status, counts per case status, cases |
| `GET` | `/audits/{id}/cases/{case_id}` | One case with facts, clauses, finding and guardrail result |
| `GET` | `/reviews` | Findings waiting for an auditor |
| `POST` | `/reviews/{review_id}` | `{"decision": "approve" \| "edit" \| "reject", "reviewer": "...", "comment": "...", "finding": {...}}` |
| `GET` | `/audits/{id}/report?format=md\|pdf\|json` | The report (409 while reviews are open; `&draft=true` for a draft) |
| `GET` | `/audits/{id}/log` | Decision log with its integrity check |

```bash
curl -X POST localhost:8000/audits -H 'content-type: application/json' -d '{"rules_only": true}'
curl localhost:8000/reviews
curl -X POST localhost:8000/reviews/AUD-20261202-ab12cd:CASE-001 \
     -H 'content-type: application/json' -d '{"decision": "approve", "reviewer": "A. Sharma"}'
curl -o report.pdf 'localhost:8000/audits/AUD-20261202-ab12cd/report?format=pdf'
```

Settings: `AUDIT_DB` (default `data/audit.db`), `AUDIT_STATE_DIR` (`data/state`: runs, checkpoints, decision log), `AUDIT_LLM` (`fake` or `azure`). Login and roles are out of scope for v1, so the reviewer names themselves in each decision.

`screen` writes `candidates.csv`, `flags.json` and `metrics.json` to `data/screening/`; `investigate` writes `findings.json` (each finding with its full step trace) to `data/findings/`.

## Repository layout

```
src/audit_copilot/
  config.py        policy limits and clause IDs
  data/            generator, ground truth, SQLite store
  screening/       rules, anomaly model, pipeline, evaluation
  rag/             clause chunking, embeddings, hybrid index
  tools/           SQL and policy tools for the agents
  agents/          cases, prompts, tool loop, schemas, runner
  guardrails/      input (PII, injection) and output (citations) checks
  llm/             Azure OpenAI adapter, fake and scripted models
  graph.py         LangGraph wiring, routing rules, human review pause
  service.py       audit runs, reviews, reports (used by the API)
  api/             FastAPI app
  report/          report builder, Markdown and PDF renderers
  decision_log.py  hash-chained decision log
  cli.py
policies/          three fictional internal policies (PAY, PROC, TE)
tests/
.github/workflows/ci.yml
```

Later milestones add `evals/` and `infra/`.

## Kurzfassung (Deutsch)

Multi-Agenten-System (LangGraph, RAG), das verdächtige Transaktionen erkennt, anhand interner Richtlinien begründet und prüffertige Berichte mit Quellenangaben erstellt. Meilenstein 1 enthält einen Generator für synthetische Buchungsdaten mit eingebauten Auffälligkeiten (gesplittete Rechnungen, Doppelzahlungen, unbekannte Lieferanten, Selbstfreigaben, runde Beträge in Hochrisikoländer, Spesen über dem Limit), drei fiktive Richtlinien sowie ein Screening aus Regeln und Isolation Forest. Meilenstein 2 ergänzt die Agenten (LangGraph): Supervisor, Ermittler mit SQL-Tools, Richtlinien-Agent mit hybrider Suche (RAG) und Prüfer, der begründete Feststellungen mit Quellen schreibt. Guardrails maskieren personenbezogene Daten, entfernen Prompt-Injection und lassen nur Feststellungen zu, deren Quellen tatsächlich existieren. Im Betrieb wird Azure OpenAI genutzt. Meilenstein 3 ergänzt die menschliche Prüfung: Feststellungen mit hohem Risiko oder geringer Sicherheit pausieren, bis eine Prüferin oder ein Prüfer sie freigibt, ändert oder verwirft. Dazu kommen eine REST-API (FastAPI), ein prüffertiger Bericht als PDF und Markdown sowie ein manipulationssicheres Entscheidungsprotokoll.
