# Agentic Audit Copilot

A multi-agent system (LangGraph, RAG) that flags suspicious company transactions, justifies each flag against internal policies, and writes an audit-ready report with sources. It is built to run as a FastAPI service in Docker on Azure, with CI/CD, monitoring, guardrails and human-in-the-loop review aligned with the EU AI Act.

All data is synthetic. The company, **Nordwind Industrietechnik GmbH**, and its three internal policies are fictional.

## Status

| Milestone | Content | State |
|---|---|---|
| 1. Skeleton | Data generator with planted red flags, policies, screening rules + anomaly model, CI | ✅ this release |
| 2. Agents | LangGraph supervisor, investigator, policy RAG, assessor, guardrails, fake-LLM tests | planned |
| 3. Review and reports | Interrupt and resume, FastAPI endpoints, PDF report, decision log | planned |
| 4. Evaluation | Ground-truth metrics and the LLM Eval Agent regression suite in CI | planned |
| 5. Azure | Docker image, Bicep, deploy pipeline, Application Insights dashboard | planned |

## How it works (milestone 1)

1. **Data generator** creates employees with a reporting line and approval limits, a vendor master list, about 2,400 invoices and expense claims for one year, and 18 planted suspicious cases. The planted cases are saved as `ground_truth` and are what everything is scored against.
2. **Screening** runs six deterministic rules, each citing the policy clause it enforces, plus an Isolation Forest anomaly score for what no rule describes. LLM agents (milestone 2) will only investigate these candidates.

| Red flag | Rule | Clause |
|---|---|---|
| Split invoices | Several invoices, one vendor and requester, within 10 days, each just below EUR 5,000, together above it | PROC-4.2 |
| Duplicate payment | Same vendor and amount within 30 days | PAY-4.1 |
| Unknown vendor | Vendor not in the master data | PROC-2.1 |
| Self-approval | Requester approved their own payment (aggravated outside 07:00–19:00 or on weekends) | PAY-3.1, PAY-3.2 |
| Round sum to high-risk country | Whole multiple of EUR 1,000 to a vendor in an Annex A jurisdiction | PAY-5.2 |
| Expense above cap | Meals > EUR 60, hotel > EUR 180 per night, taxi > EUR 80 | TE-3.1 to TE-3.3 |

Limits live in `src/audit_copilot/config.py`. A test checks that every clause the code cites, and every limit it uses, is actually written in `policies/`, so the code and the policy text cannot drift apart.

Current result on the default dataset (seed 42):

```
Planted cases detected: 18/18 (recall 100%)
Flagged transactions:   50 (precision 54%, rules only 100%)
```

The anomaly model adds candidates no rule explains; in milestone 2 the agents decide whether they are findings.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

audit-copilot generate --out data            # synthetic data -> data/audit.db + CSVs
audit-copilot screen --db data/audit.db --evaluate

pytest
ruff check .
```

`screen` writes `candidates.csv`, `flags.json` and `metrics.json` to `data/screening/`.

## Repository layout

```
src/audit_copilot/
  config.py        policy limits and clause IDs
  data/            generator, ground truth, SQLite store
  screening/       rules, anomaly model, pipeline, evaluation
  cli.py
policies/          three fictional internal policies (PAY, PROC, TE)
tests/
.github/workflows/ci.yml
```

Later milestones add `rag/`, `agents/`, `graph.py`, `tools/`, `guardrails/`, `llm/`, `api/`, `evals/` and `infra/`.

## Kurzfassung (Deutsch)

Multi-Agenten-System (LangGraph, RAG), das verdächtige Transaktionen erkennt, anhand interner Richtlinien begründet und prüffertige Berichte mit Quellenangaben erstellt. Meilenstein 1 enthält einen Generator für synthetische Buchungsdaten mit eingebauten Auffälligkeiten (gesplittete Rechnungen, Doppelzahlungen, unbekannte Lieferanten, Selbstfreigaben, runde Beträge in Hochrisikoländer, Spesen über dem Limit), drei fiktive Richtlinien sowie ein Screening aus Regeln und Isolation Forest. Alle 18 eingebauten Fälle werden erkannt.
