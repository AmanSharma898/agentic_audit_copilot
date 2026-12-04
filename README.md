# Agentic Audit Copilot

A multi-agent system (LangGraph, RAG) that flags suspicious company transactions, justifies each flag against internal policies, and writes an audit-ready report with sources. It is built to run as a FastAPI service in Docker on Azure, with CI/CD, monitoring, guardrails and human-in-the-loop review aligned with the EU AI Act.

All data is synthetic. The company, **Nordwind Industrietechnik GmbH**, and its three internal policies are fictional.

## Status

| Milestone | Content | State |
|---|---|---|
| 1. Skeleton | Data generator with planted red flags, policies, screening rules + anomaly model, CI | ✅ done |
| 2. Agents | LangGraph supervisor, investigator, policy RAG, assessor, guardrails, fake-LLM tests | ✅ done |
| 3. Review and reports | Interrupt and resume, FastAPI endpoints, PDF report, decision log | ✅ done |
| 4. Evaluation | Ground-truth metrics and a regression gate in CI | ✅ done |
| 4b. Databricks | Medallion pipeline (bronze, silver, gold), screening rules as Spark SQL, anomaly model in MLflow and Unity Catalog, agents reading from Databricks | ✅ this release |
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

## Evaluation

`audit-copilot eval` runs the whole pipeline on several seeds. Each seed is a fresh synthetic company with its own 18 planted cases. The run is scored against the ground truth and checked against the committed baseline in `evals/baseline.json`:

| Metric | Meaning | Gate |
|---|---|---|
| Screening recall | planted cases that screening flags | 100% |
| Correct policy | planted cases whose finding cites the planted clause | 100% |
| Red flag accuracy | planted cases with the right red flag | 100% |
| Planted confirmed | planted cases reported as findings, not cleared | 100% |
| Citation validity | findings whose every cited clause and transaction exists | 100% |
| Review routing | high-risk or guardrail-rejected findings sent to a human | 100% |
| False alarm rate | cases never planted that are reported as findings | at most 10% |
| Tokens, seconds, euros per audit | cost and speed (euros with `--price-in`/`--price-out`) | warning at +25% tokens |

The baseline also lists the expected finding (red flag and clause) for every planted case on every seed. CI fails if any seed drops below a gate, or if any planted case is no longer reported with its expected clause, so a prompt, model or rule change that misses a case is stopped before deployment. After a deliberate change, run `audit-copilot eval --update-baseline` and review the diff.

Each run writes `eval_report.md`, `eval_metrics.json` and `eval_cases.jsonl`. The JSONL file has one line per case, with `input`, `actual_output`, `expected_output`, `retrieval_context`, `scores` and `metadata`: the field names LLM evaluation tools use, so a tool such as DeepEval or Ragas can score the same cases. The manual workflow **Evaluate with Azure OpenAI** runs the same gate against the real model once the Azure secrets are set.

Current result with the offline fake model, seeds 7, 42 and 2026: every gated metric at 100% and no false alarms. Building the suite found two bugs, both fixed here: the generator rounded tiny invoices up to the same amount, faking duplicate payments, and the split-invoice rule counted two copies of one invoice as a split.

## Databricks

The data and screening layer also runs on Databricks. Raw files land in a Unity Catalog volume and are refined in three Delta layers; the agents then read the cleaned tables from Databricks.

```mermaid
flowchart LR
    V[CSV files<br/>Unity Catalog volume] --> B[bronze_*<br/>raw, unchanged]
    B --> S[silver_*<br/>typed, deduplicated,<br/>IBANs masked]
    S --> F[gold_flags<br/>6 rules as Spark SQL,<br/>clause per flag]
    S --> M[MLflow run<br/>Isolation Forest,<br/>registered in Unity Catalog]
    M --> A[gold_anomaly_scores]
    F --> C[cases]
    A --> C
    S -->|SQL tools| I[investigator agent]
    C --> I
```

| Layer | Tables | What happens |
|---|---|---|
| Bronze | `bronze_transactions`, `bronze_vendors`, `bronze_employees`, `bronze_ground_truth` | CSVs loaded unchanged, every column as text |
| Silver | `silver_transactions`, `silver_vendors`, `silver_employees` | Types cast (timestamps without time zone), duplicates removed, IBANs reduced to `****1234` |
| Gold | `gold_flags`, `gold_anomaly_scores` | The six rules as Spark SQL with the limits from `config.py`; the Isolation Forest logged with MLflow and registered as `<catalog>.<schema>.audit_anomaly_model` |

**Same results as the local pipeline.** `tests/test_databricks.py` runs the real medallion code in a local Spark session with ANSI SQL on (as on Databricks) and checks that every flag (rule, transactions, clause, severity and reason text), every anomaly score, every case and every agent tool answer is identical to the SQLite/pandas version, that all planted rule cases are caught, and that no IBAN reaches silver. CI runs it in the `databricks-pipeline` job. Split invoices need sequential clustering, so Spark SQL narrows the invoices to the band just below the approval limit and the same Python function as locally clusters that small set.

**Run it on Databricks Free Edition**

```bash
pip install -e ".[databricks]"
audit-copilot generate --out data
export DATABRICKS_HOST=https://<workspace>.cloud.databricks.com DATABRICKS_TOKEN=<token>
audit-copilot databricks upload --data data     # creates workspace.audit and the raw volume

databricks bundle deploy                         # Databricks CLI, uses databricks.yml
databricks bundle run audit_copilot_pipeline     # setup -> bronze -> silver -> gold
```

Without the CLI: add the repository as a Git folder in the workspace and run the notebooks in `databricks/notebooks/` in order (`00_setup` to `05_explore`).

**Let the agents read from Databricks.** Create (or use) a SQL warehouse, copy its HTTP path, then:

```bash
export DATABRICKS_HTTP_PATH=/sql/1.0/warehouses/<id>
audit-copilot investigate --source databricks --limit 5 --evaluate
audit-copilot serve --source databricks          # or AUDIT_SOURCE=databricks for the API
```

The investigator's SQL tools then query `silver_*` through the warehouse (`databricks-sql-connector`), and cases come from the gold tables. The same SQL runs on SQLite, a SQL warehouse or a Spark session (`data/backends.py`); it uses named parameters, which all three understand. Settings: `DATABRICKS_CATALOG` (default `workspace`), `DATABRICKS_SCHEMA` (`audit`), `DATABRICKS_VOLUME` (`raw`).

**The UI on Databricks data.** With `DATABRICKS_HOST`, `DATABRICKS_HTTP_PATH` and `DATABRICKS_TOKEN` set, the sidebar of the Streamlit UI gets a **Data source** switch (start on Databricks with `audit-copilot ui --source databricks`). The dashboard then reads the silver tables and the gold flags and scores, the agents query the warehouse, and audits on Databricks data are kept apart from local ones. On Streamlit Community Cloud, add the three settings and `AUDIT_SOURCE = "databricks"` as secrets.

**Everything inside Databricks.** The `00_setup` task generates the synthetic company straight into the volume (job parameter `generate_seed`, default 42), so `databricks bundle run audit_copilot_pipeline`, or running the notebooks from a Git folder, needs no upload. Set `generate_seed` to an empty value to keep files you uploaded.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

audit-copilot generate --out data            # synthetic data -> data/audit.db + CSVs
audit-copilot screen --db data/audit.db --evaluate
audit-copilot investigate --db data/audit.db --evaluate             # offline fake model
audit-copilot investigate --db data/audit.db --llm azure --limit 5  # needs .env with Azure
audit-copilot eval                                                  # 3 seeds vs the baseline

pytest
ruff check .
```

## User interface (Streamlit)

```bash
pip install -e ".[ui]"
audit-copilot ui               # opens http://localhost:8501
```

The UI runs on the same service as the API, so audits started in one show up in the other. On first start it offers to generate demo data.

| Page | What you can do |
|---|---|
| Overview | Headline numbers, flagged transactions by red flag, findings by risk, case outcomes, spend per month with the months that have findings highlighted |
| Run audit | Start an audit (all cases, rule-based only, or the first N) and see past audits; regenerate the demo data |
| Review queue | Read each paused finding with its rationale, policy clauses, transactions, the investigator's facts and the agents' steps; approve, edit or reject it |
| Findings & report | All cases with their status; download the report as PDF or Markdown (a draft while reviews are open) |
| Decision log | Integrity check, every step filtered by case or actor, tokens by agent, and the full record of any entry |
| Evaluation | Run the evaluation on chosen seeds and see the regression gate, metrics per seed and misses |

Every page explains itself: a "How this works" panel and a two-minute tour on the Overview, tooltips on the headline numbers, a legend for the case statuses, the four reasons a finding waits for review (and that waiting is deliberate human oversight, not a stuck audit), what each decision does, how the hash-chained decision log proves integrity, and what the evaluation gate checks.

Pages can be linked directly, e.g. `http://localhost:8501/?page=Review%20queue`.

### Online demo (Streamlit Community Cloud)

`streamlit_app.py` at the repository root runs the UI in demo mode: on first start it generates the synthetic company and runs one audit, so the app opens with findings waiting for review. The sidebar has **Reset demo** to start again, and the review queue has a clearly labelled shortcut that approves the remaining findings (each approval still logged under the reviewer's name), to reach the final report quickly. Streamlit Community Cloud installs `requirements.txt`; deploy with repository `AmanSharma898/agentic_audit_copilot` and main file `streamlit_app.py`. It uses the offline demo model unless Azure OpenAI settings are added as secrets:

```toml
AUDIT_LLM = "azure"
AZURE_OPENAI_ENDPOINT = "https://<resource>.openai.azure.com/"
AZURE_OPENAI_API_KEY = "..."
AZURE_OPENAI_DEPLOYMENT = "gpt-4o-mini"
```

Run the same thing locally with `streamlit run streamlit_app.py`.

![Overview](docs/screenshots/overview.png)

![Review queue](docs/screenshots/review.png)

<details><summary>Decision log and evaluation</summary>

![Decision log](docs/screenshots/decision-log.png)

![Evaluation](docs/screenshots/evaluation.png)

</details>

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
  evals/           multi-seed evaluation, regression gate, JSONL export
  ui/              Streamlit app and charts
  databricks/      medallion pipeline, Unity Catalog settings, Databricks source, volume upload
  data/backends.py the same SQL on SQLite, a Databricks SQL warehouse or Spark
  cli.py
policies/          three fictional internal policies (PAY, PROC, TE)
evals/baseline.json  expected findings and gates for the regression check
databricks/notebooks/  Databricks notebooks: setup, bronze, silver, gold rules, anomaly model, explore
databricks.yml         Databricks Asset Bundle: notebooks + job on serverless compute
tests/
.github/workflows/ci.yml
```

Milestone 5 adds `infra/` and the Dockerfile.

## Kurzfassung (Deutsch)

Multi-Agenten-System (LangGraph, RAG), das verdächtige Transaktionen erkennt, anhand interner Richtlinien begründet und prüffertige Berichte mit Quellenangaben erstellt. Meilenstein 1 enthält einen Generator für synthetische Buchungsdaten mit eingebauten Auffälligkeiten (gesplittete Rechnungen, Doppelzahlungen, unbekannte Lieferanten, Selbstfreigaben, runde Beträge in Hochrisikoländer, Spesen über dem Limit), drei fiktive Richtlinien sowie ein Screening aus Regeln und Isolation Forest. Meilenstein 2 ergänzt die Agenten (LangGraph): Supervisor, Ermittler mit SQL-Tools, Richtlinien-Agent mit hybrider Suche (RAG) und Prüfer, der begründete Feststellungen mit Quellen schreibt. Guardrails maskieren personenbezogene Daten, entfernen Prompt-Injection und lassen nur Feststellungen zu, deren Quellen tatsächlich existieren. Im Betrieb wird Azure OpenAI genutzt. Meilenstein 3 ergänzt die menschliche Prüfung: Feststellungen mit hohem Risiko oder geringer Sicherheit pausieren, bis eine Prüferin oder ein Prüfer sie freigibt, ändert oder verwirft. Dazu kommen eine REST-API (FastAPI), ein prüffertiger Bericht als PDF und Markdown sowie ein manipulationssicheres Entscheidungsprotokoll. Meilenstein 4 ergänzt die Evaluation: Auf mehreren synthetischen Datensätzen werden Erkennungsrate, korrekte Richtlinie, gültige Quellen, Weiterleitung an Menschen, Fehlalarme sowie Tokens und Laufzeit gemessen; eine Regressionsprüfung in CI verhindert, dass eine Änderung an Prompt, Modell oder Regeln einen Fall übersieht. Meilenstein 4b bringt die Daten- und Screening-Schicht auf Databricks: Rohdaten in einem Unity-Catalog-Volume, Bronze-, Silver- und Gold-Tabellen in Delta Lake, die sechs Prüfregeln als Spark SQL, das Anomalie-Modell mit MLflow versioniert und in Unity Catalog registriert; die Agenten lesen die bereinigten Tabellen über ein SQL Warehouse. Tests stellen sicher, dass Databricks und die lokale Version identische Ergebnisse liefern.
