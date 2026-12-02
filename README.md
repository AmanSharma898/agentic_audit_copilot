# Agentic Audit Copilot

A multi-agent system (LangGraph, RAG) that flags suspicious company transactions, justifies each flag against internal policies, and writes an audit-ready report with sources. It is built to run as a FastAPI service in Docker on Azure, with CI/CD, monitoring, guardrails and human-in-the-loop review aligned with the EU AI Act.

All data is synthetic. The company, **Nordwind Industrietechnik GmbH**, and its three internal policies are fictional.

## Status

| Milestone | Content | State |
|---|---|---|
| 1. Skeleton | Data generator with planted red flags, policies, screening rules + anomaly model, CI | ✅ done |
| 2. Agents | LangGraph supervisor, investigator, policy RAG, assessor, guardrails, fake-LLM tests | ✅ this release |
| 3. Review and reports | Interrupt and resume, FastAPI endpoints, PDF report, decision log | planned |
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
```

| Agent | Job | Tools |
|---|---|---|
| Supervisor | Proposes the next step; code enforces the hard rules (no finding without facts and clauses, at most two assessor attempts, a step budget) | none |
| Investigator | Establishes facts, each tied to transaction IDs | `query_transactions`, `get_vendor`, `get_employee` |
| Policy agent | Finds and verifies the governing clauses | `search_policies` (BM25 + vectors, rank fusion), `get_clause` |
| Assessor | Writes the finding: red flag, risk, confidence, rationale, citations | none (Pydantic schema) |

**Guardrails.** Before anything reaches the model, IBANs, e-mail addresses and employee names are masked, and free text that reads like instructions to the model is removed and the case flagged. After the assessor, every cited clause and transaction ID must exist; a rejected finding goes back once with the problems listed, then to a human.

**Human review.** A case is marked for review if the finding is high risk, confidence is below 0.7, the guardrail rejected it, or the data contained a possible prompt injection. Milestone 3 turns this into a real pause (LangGraph interrupt) with approve, edit or reject endpoints.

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
  graph.py         LangGraph wiring and routing rules
  cli.py
policies/          three fictional internal policies (PAY, PROC, TE)
tests/
.github/workflows/ci.yml
```

Later milestones add `api/`, `evals/` and `infra/`.

## Kurzfassung (Deutsch)

Multi-Agenten-System (LangGraph, RAG), das verdächtige Transaktionen erkennt, anhand interner Richtlinien begründet und prüffertige Berichte mit Quellenangaben erstellt. Meilenstein 1 enthält einen Generator für synthetische Buchungsdaten mit eingebauten Auffälligkeiten (gesplittete Rechnungen, Doppelzahlungen, unbekannte Lieferanten, Selbstfreigaben, runde Beträge in Hochrisikoländer, Spesen über dem Limit), drei fiktive Richtlinien sowie ein Screening aus Regeln und Isolation Forest. Meilenstein 2 ergänzt die Agenten (LangGraph): Supervisor, Ermittler mit SQL-Tools, Richtlinien-Agent mit hybrider Suche (RAG) und Prüfer, der begründete Feststellungen mit Quellen schreibt. Guardrails maskieren personenbezogene Daten, entfernen Prompt-Injection und lassen nur Feststellungen zu, deren Quellen tatsächlich existieren. Im Betrieb wird Azure OpenAI genutzt.
