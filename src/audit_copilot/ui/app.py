"""Streamlit UI for the Agentic Audit Copilot.

Run with ``audit-copilot ui``. It works on the same service as the API, in-process, so audits
started here show up in the API and the other way round. Settings come from the environment:
AUDIT_DB, AUDIT_STATE_DIR, AUDIT_LLM (fake|azure), AUDIT_EVAL_DIR, AUDIT_BASELINE, and
AUDIT_SOURCE (local|databricks). With DATABRICKS_HOST, DATABRICKS_HTTP_PATH and DATABRICKS_TOKEN
set, the sidebar can switch the data source to the Databricks tables.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from audit_copilot.agents.schemas import Citation, Finding, ReviewDecision
from audit_copilot.data import generate, save_sqlite
from audit_copilot.data.source import LocalSource, databricks_configured
from audit_copilot.graph import REVIEW_CONFIDENCE
from audit_copilot.report.builder import RED_FLAG_LABELS, STATUS_LABELS
from audit_copilot.report.markdown import render_markdown
from audit_copilot.report.pdf import render_pdf
from audit_copilot.screening import screen
from audit_copilot.service import AuditService, ServiceError
from audit_copilot.ui import charts

DB = os.environ.get("AUDIT_DB", "data/audit.db")
STATE = os.environ.get("AUDIT_STATE_DIR", "data/state")
LLM = os.environ.get("AUDIT_LLM", "fake")
EVAL_DIR = Path(os.environ.get("AUDIT_EVAL_DIR", "eval-results"))
BASELINE = Path(os.environ.get("AUDIT_BASELINE", "evals/baseline.json"))
DEMO = os.environ.get("AUDIT_DEMO", "").lower() in ("1", "true", "yes")
DEMO_SEED = int(os.environ.get("AUDIT_DEMO_SEED", "42"))
MODEL_LABELS = {"fake": "offline demo model", "azure-openai": "Azure OpenAI",
                "scripted": "scripted test model"}
PAGES = ["Overview", "Run audit", "Review queue", "Findings & report", "Decision log",
         "Evaluation"]
SOURCES = {"local": "Local file (SQLite)", "databricks": "Databricks (Unity Catalog)"}
RISK_BADGE = {"high": ("#dc3c3d", "#ffffff"), "medium": ("#f18a59", "#ffffff"),
              "low": ("#fbb315", "#0b0b0b")}

st.set_page_config(page_title="Agentic Audit Copilot", page_icon="🔎", layout="wide")


# ---------------------------------------------------------------- shared helpers


def state_dir(source: str) -> str:
    """Audits on Databricks data are kept apart from audits on the local file."""
    return STATE if source == "local" else str(Path(STATE) / source)


def make_source(source: str, db: str):
    if source == "databricks":
        from audit_copilot.databricks.source import DatabricksSource

        return DatabricksSource()
    return LocalSource(db)


@st.cache_resource(show_spinner="Loading policies and connecting to the data...")
def get_service(db: str, state: str, llm: str, source: str = "local") -> AuditService:
    from audit_copilot.llm import make_llm
    from audit_copilot.rag import PolicyIndex

    return AuditService(None, state, make_llm(llm),
                        PolicyIndex.from_folder(os.environ.get("AUDIT_POLICY_DIR") or None),
                        source=make_source(source, db))


def _summarize(tx: pd.DataFrame, vendors: pd.DataFrame, result) -> dict:
    flags = [{"rule": f.rule, "txn_id": t} for f in result.flags for t in f.txn_ids]
    return {"transactions": tx, "vendors": vendors,
            "flags": pd.DataFrame(flags, columns=["rule", "txn_id"]),
            "candidates": result.candidates}


@st.cache_data(show_spinner="Screening transactions...")
def load_data(db: str, mtime: float) -> dict:
    tx, vendors = LocalSource(db).tables()
    return _summarize(tx, vendors, screen(tx, vendors))


@st.cache_data(show_spinner="Reading the silver and gold tables from Databricks...", ttl=600)
def load_databricks_data() -> dict:
    """Transactions from the silver table; flags and scores from the gold tables the
    Databricks pipeline wrote (cached for 10 minutes)."""
    src = make_source("databricks", "")
    tx, vendors = src.tables()
    return _summarize(tx, vendors, src.screening())


def eur(x: float) -> str:
    return f"EUR {x:,.2f}"


def risk_badge(level: str | None) -> str:
    if level not in RISK_BADGE:
        return ""
    bg, fg = RISK_BADGE[level]
    return (f"<span style='background:{bg};color:{fg};padding:2px 8px;border-radius:4px;"
            f"font-size:0.8rem;font-weight:600'>{level.upper()} RISK</span>")


def flag_label(rule: str | None) -> str:
    return RED_FLAG_LABELS.get(rule or "", rule or "-")


def flash() -> None:
    if msg := st.session_state.pop("flash", None):
        st.success(msg)


def generate_data(seed: int, invoices: int, expenses: int) -> None:
    ds = generate(seed, n_invoices=invoices, n_expenses=expenses)
    save_sqlite(ds, DB)
    get_service.clear()
    load_data.clear()


def model_label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def go_to(page_name: str) -> None:  # button callback: runs before the page radio is drawn
    st.session_state["page"] = page_name


STATUS_HELP = {
    "awaiting_review": "The agents finished, but the finding is paused until a person decides.",
    "auto_accepted": "Medium or low risk, confident and every citation checked: accepted "
                     "without review.",
    "approved": "A reviewer confirmed the finding as written.",
    "edited": "A reviewer changed the finding (risk, rationale or citations), then approved it.",
    "rejected": "A reviewer decided it is not a finding; it is listed as cleared in the report.",
    "failed": "The investigation stopped with an error; see the decision log.",
}

REVIEW_RULES = f"""A finding pauses for a human auditor when **any** of these is true:

- it is a **high-risk** finding,
- the model's **confidence is below {REVIEW_CONFIDENCE:.0%}**,
- the **citation guardrail rejected** it (a cited clause or transaction does not exist),
- the data contained text that looks like a **prompt injection**.

Everything else (confident medium- and low-risk findings) is accepted automatically. Pausing
is deliberate: the AI proposes, a person decides (human oversight, EU AI Act Art. 14). The
pause is a LangGraph interrupt with a checkpoint, so a paused case survives a restart."""


def status_legend() -> None:
    with st.expander("What do the case statuses mean?"):
        st.markdown("\n".join(f"- **{STATUS_LABELS.get(k, k)}**: {v}"
                              for k, v in STATUS_HELP.items()))


def how_it_works(expanded: bool) -> None:
    with st.expander("How this works", expanded=expanded):
        st.markdown(
            "The copilot audits one year of bookings of **Nordwind Industrietechnik GmbH**, a "
            "fictional company. All data is synthetic; 18 suspicious cases were planted on "
            "purpose so the results can be checked.\n\n"
            "1. **Screening**: six rules (split invoices, duplicate payments, unknown vendors, "
            "self-approval, round sums to high-risk countries, expenses above the cap) plus an "
            "anomaly model flag suspicious transactions.\n"
            "2. **Agents** investigate each case: an *investigator* queries the data with SQL "
            "tools, a *policy agent* finds the governing clauses in the internal policies "
            "(RAG), an *assessor* writes the finding, and a *supervisor* keeps them in order.\n"
            "3. **Guardrails** mask personal data before the model sees it and reject any "
            "finding that cites a clause or transaction that does not exist.\n"
            "4. **Human review**: risky or uncertain findings wait for an auditor "
            "(**Review queue**).\n"
            "5. **Report**: once every paused finding is decided, the audit report is ready as "
            "PDF or Markdown, with sources. Every step is in the tamper-evident **Decision log**."
        )


def quick_tour() -> None:
    with st.expander("Try it in 2 minutes"):
        st.markdown(
            "1. Open **Review queue** and read the first finding: rationale, policy clauses, "
            "transactions and the agents' steps.\n"
            "2. Enter your name, choose **Approve**, **Edit and approve** or **Reject**, and "
            "submit.\n"
            "3. Use **Demo shortcut: approve the rest** to decide the remaining findings.\n"
            "4. Open **Findings & report** and download the final PDF report.\n"
            "5. Open **Decision log** to see your decisions recorded next to every agent step."
        )


@st.cache_resource
def demo_lock() -> threading.Lock:  # one setup at a time, across all visitors
    return threading.Lock()


def setup_demo() -> None:
    """A fresh demo: the synthetic company and one audit with findings waiting for review."""
    get_service.clear()  # close the old service before its files go
    shutil.rmtree(STATE, ignore_errors=True)
    generate_data(DEMO_SEED, 1_500, 900)
    get_service(DB, STATE, LLM).start_audit()


# ---------------------------------------------------------------- data source

st.sidebar.title("🔎 Audit Copilot")
_source_options = ["local"] + (["databricks"] if databricks_configured() else [])
if "source" not in st.session_state:
    wanted = os.environ.get("AUDIT_SOURCE", "local").lower()
    st.session_state["source"] = wanted if wanted in _source_options else "local"
if len(_source_options) > 1:
    st.sidebar.radio("Data source", _source_options, key="source", format_func=SOURCES.get,
                     help="Local: the SQLite file from `audit-copilot generate`, screened in "
                          "pandas. Databricks: the silver tables in Unity Catalog through a SQL "
                          "warehouse, with flags and anomaly scores from the gold tables.")
SOURCE = st.session_state["source"]
if os.environ.get("AUDIT_SOURCE", "").lower() == "databricks" and SOURCE == "local" \
        and not databricks_configured():
    st.sidebar.warning("AUDIT_SOURCE is databricks, but DATABRICKS_HOST, DATABRICKS_HTTP_PATH "
                       "or DATABRICKS_TOKEN is missing, so the local data is used.")

# ---------------------------------------------------------------- first run


if SOURCE == "local" and not Path(DB).exists() and DEMO:
    with demo_lock():
        if not Path(DB).exists():
            with st.spinner("Setting up the demo: generating a synthetic company and running "
                            "an audit. This takes a few seconds..."):
                setup_demo()
    st.rerun()

if SOURCE == "local" and not Path(DB).exists():
    st.title("🔎 Agentic Audit Copilot")
    st.write("No transaction data yet. Generate a synthetic company with planted red flags "
             "to start.")
    seed = st.number_input("Seed", value=42, step=1, key="first_seed")
    if st.button("Generate demo data", type="primary", key="first_generate"):
        with st.spinner("Generating..."):
            generate_data(int(seed), 1_500, 900)
        st.rerun()
    st.stop()

try:
    svc = get_service(DB, state_dir(SOURCE), LLM, SOURCE)
    data = (load_databricks_data() if SOURCE == "databricks"
            else load_data(DB, Path(DB).stat().st_mtime))
except Exception as e:  # Databricks unreachable, tables missing, ...
    st.title("🔎 Agentic Audit Copilot")
    st.error(f"Could not read the data from {SOURCES[SOURCE]}: {e}")
    if SOURCE == "databricks":
        st.markdown("Check that the SQL warehouse is running and that the pipeline has run "
                    "(job `audit_copilot_pipeline`, or the notebooks in `databricks/notebooks/` "
                    "in order). Switch the data source in the sidebar to keep working locally.")
    st.stop()

if "pending_run_id" in st.session_state:  # set by "Start audit" before the selector exists
    st.session_state["run_id"] = st.session_state.pop("pending_run_id")

# ---------------------------------------------------------------- sidebar

if DEMO:
    st.sidebar.info(f"**Demo** · synthetic company · {model_label(svc.llm.name)}"
                    + (" (production uses Azure OpenAI)" if svc.llm.name == "fake" else ""))
    with st.sidebar.expander("About this demo"):
        st.markdown(
            "An AI copilot for internal audit: it flags suspicious transactions, explains each "
            "flag against the company's policies, and writes a report with sources. Risky "
            "findings always wait for a human decision.\n\n"
            + ("The **offline demo model** gives scripted, repeatable answers so the demo "
               "needs no API key; it calls the same tools and passes the same guardrails as the "
               "real model. Production runs on **Azure OpenAI**."
               if svc.llm.name == "fake" else
               f"Answers come from **{model_label(svc.llm.name)}**.")
        )
if "page" not in st.session_state:  # deep link: ?page=Review%20queue
    wanted = st.query_params.get("page")
    st.session_state["page"] = wanted if wanted in PAGES else PAGES[0]
page = st.sidebar.radio("Go to", PAGES, key="page")
audits = svc.list_audits()
run_id: str | None = None
if audits:
    ids = [a["run_id"] for a in audits]
    if st.session_state.get("run_id") not in ids:
        st.session_state["run_id"] = ids[0]
    labels = {a["run_id"]: f"{a['run_id']} · {a['status'].replace('_', ' ')}" for a in audits}
    run_id = st.sidebar.selectbox("Audit run", ids, format_func=labels.get, key="run_id")
else:
    st.sidebar.info("No audit yet: start one under **Run audit**.")
st.sidebar.divider()
data_label = (f"Databricks `{svc.source.describe().removeprefix('databricks:')}`"
              if SOURCE == "databricks" else f"`{DB}`")
st.sidebar.caption(f"Model: **{model_label(svc.llm.name)}**  \nData: {data_label}  \n"
                   "All data is synthetic.")
if DEMO and SOURCE == "local" and st.sidebar.button("Reset demo", key="reset_demo",
                              help="Start again from a fresh company and audit"):
    with demo_lock(), st.spinner("Resetting the demo..."):
        setup_demo()
    for key in ("run_id", "review_choice", "log_seq", "log_case"):
        st.session_state.pop(key, None)
    st.session_state["flash"] = "Demo reset: a fresh audit is waiting for review."
    st.rerun()


# ---------------------------------------------------------------- pages


def page_overview() -> None:
    st.header("Overview")
    flash()
    how_it_works(expanded=DEMO and not st.session_state.get("seen_intro"))
    st.session_state["seen_intro"] = True
    if DEMO:
        quick_tour()
    if SOURCE == "databricks":
        st.info(f"**Data from Databricks** ({svc.source.describe().removeprefix('databricks:')}"
                "): transactions come from the cleaned *silver* tables, flags and anomaly "
                "scores from the *gold* tables the Databricks pipeline wrote (rules as Spark "
                "SQL, anomaly model tracked in MLflow). The agents query the same tables "
                "through a SQL warehouse.")
    tx = data["transactions"]
    audit = svc.get_audit(run_id, with_cases=False) if run_id else None
    states = svc.case_states(run_id) if run_id else []
    findings = [s for s in states if (s.get("finding") or {}).get("is_finding")
                and s.get("status") not in ("rejected", "failed")]

    pending = audit["case_status"].get("awaiting_review", 0) if audit else 0
    c = st.columns(5)
    c[0].metric("Transactions", f"{len(tx):,}", help="Invoices and expense claims in the data.")
    c[1].metric("Volume", f"EUR {tx.amount_eur.sum() / 1e6:,.1f}m",
                help="Total amount of all transactions.")
    c[2].metric("Flagged by screening", f"{len(data['candidates']):,}",
                help="Transactions hit by at least one rule or by the anomaly model. Only "
                     "these are investigated by the agents.")
    c[3].metric("Findings", len(findings) if audit else "-",
                help="Cases the agents confirmed as a breach in the selected audit, "
                     "excluding findings a reviewer rejected.")
    c[4].metric("Awaiting review", pending if audit else "-",
                help="Findings paused for a human decision. This is by design: high-risk, "
                     "low-confidence or guardrail-rejected findings always wait for an "
                     "auditor.")
    if pending:
        box = st.container(border=True)
        box.markdown(f"**{pending} finding(s) are waiting for your decision.** This is not an "
                     "error: the copilot never finalises a risky or uncertain finding on its "
                     "own. Decide them in the review queue to get the final report.")
        box.button("Open the review queue", on_click=go_to, args=("Review queue",),
                   type="primary", key="overview_to_review")

    left, right = st.columns(2)
    with left:
        st.subheader("Flagged transactions by red flag")
        if data["flags"].empty:
            st.info("Screening flagged nothing.")
        else:
            counts = (data["flags"].drop_duplicates()
                      .assign(red_flag=lambda d: d.rule.map(flag_label))
                      .groupby("red_flag").size().reset_index(name="transactions"))
            st.altair_chart(charts.ranked_bars(counts, "red_flag", "transactions",
                                               value_title="Transactions"),
                            width="stretch", theme=None)
    with right:
        st.subheader("Findings by risk")
        if not audit:
            st.info("Run an audit to see findings.")
        else:
            risk = Counter(s["finding"]["risk_level"] for s in findings)
            st.altair_chart(charts.risk_bars(dict(risk)), width="stretch", theme=None)
            outcome = Counter(STATUS_LABELS.get(s.get("status"), s.get("status"))
                              for s in states)
            st.subheader("Case outcomes")
            st.altair_chart(
                charts.ranked_bars(pd.DataFrame(outcome.items(), columns=["outcome", "cases"]),
                                   "outcome", "cases", value_title="Cases"),
                width="stretch", theme=None)
            status_legend()

    st.subheader("Spend per month" + (" (months with findings highlighted)" if audit else ""))
    monthly = (tx.assign(month=tx.booked_at.dt.to_period("M").dt.to_timestamp())
               .groupby("month").amount_eur.sum().reset_index())
    highlight = None
    if findings:
        ids = {t for s in findings for t in s["case"]["txn_ids"]}
        months = (tx[tx.txn_id.isin(ids)].booked_at.dt.to_period("M").dt.to_timestamp()
                  .value_counts())
        monthly["findings"] = monthly.month.map(months).fillna(0).astype(int)
        highlight = "findings"
    st.altair_chart(charts.monthly_columns(monthly, "amount_eur", value_title="EUR",
                                           highlight=highlight),
                    width="stretch", theme=None)


def page_run() -> None:
    st.header("Run an audit")
    flash()
    st.write("Screening flags suspicious transactions; the agents investigate each case and "
             "pause risky or uncertain findings for your review.")
    st.caption("An audit's status stays **awaiting review** until every paused finding is "
               "decided, then it changes to **completed** and the final report is available.")
    rules_only = st.checkbox("Only rule-based cases (skip anomaly-only cases)", key="rules_only")
    limit = st.number_input("Investigate at most this many cases (0 = all)", min_value=0,
                            max_value=1_000, value=0, step=1, key="limit")
    if st.button("Start audit", type="primary", key="start_audit"):
        with st.spinner(f"Screening and investigating with the {svc.llm.name} model..."):
            try:
                audit = svc.start_audit(limit=int(limit) or None, rules_only=rules_only)
            except Exception as e:  # shown, and recorded on the audit
                st.error(f"The audit failed: {e}")
                return
        pending = audit["case_status"].get("awaiting_review", 0)
        st.session_state["pending_run_id"] = audit["run_id"]
        st.session_state["flash"] = (f"Audit {audit['run_id']} finished: {audit['cases_done']} "
                                     f"cases, {pending} waiting for your review.")
        st.rerun()

    if audits:
        st.subheader("Audits")
        st.dataframe(pd.DataFrame([{
            "Audit": a["run_id"], "Started": a["created_at"][:16].replace("T", " ") + " UTC",
            "Status": a["status"].replace("_", " "),
            "Model": a["llm"], "Cases": a["cases_total"],
            "Awaiting review": a["case_status"].get("awaiting_review", 0),
        } for a in audits]), hide_index=True, width="stretch")
        status_legend()

    if SOURCE == "databricks":
        with st.expander("Refresh the Databricks data"):
            st.markdown(
                "The data lives in Unity Catalog. To load a new synthetic company, run the job "
                "`audit_copilot_pipeline` again (it generates the data in `00_setup`, then "
                "builds bronze, silver and gold), or upload new CSVs with "
                "`audit-copilot databricks upload` first. The UI re-reads the tables every "
                "10 minutes.")
            if st.button("Re-read the tables now", key="reread_databricks"):
                load_databricks_data.clear()
                st.rerun()
        return

    with st.expander("Generate new demo data"):
        st.warning("This replaces the transaction data. Audits already run will no longer "
                   "match it.")
        a, b, c = st.columns(3)
        seed = a.number_input("Seed", value=42, step=1, key="gen_seed")
        inv = b.number_input("Invoices", value=1_500, step=100, key="gen_inv")
        exp = c.number_input("Expense claims", value=900, step=100, key="gen_exp")
        if st.button("Generate", key="generate"):
            generate_data(int(seed), int(inv), int(exp))
            st.session_state["flash"] = f"New data generated with seed {int(seed)}."
            st.rerun()


def _case_trace(case_id: str) -> pd.DataFrame:
    entries = svc.decision_log(run_id, case_id)["entries"]
    rows = []
    for e in entries:
        if e["action"] in ("llm_call", "review_requested"):
            continue
        d = e["details"]
        detail = (d.get("route") and f"→ {d['route']}" + (f" (override: {d['override']})"
                                                        if d.get("override") else "")) \
            or (d.get("tool_calls") and ", ".join(c["tool"] for c in d["tool_calls"])) \
            or ("passed" if d.get("passed") else "; ".join(d.get("problems", []))
                if "passed" in d else "") \
            or d.get("status") or d.get("decision") or ""
        rows.append({"Step": e["action"], "Actor": e["actor"], "Detail": detail,
                     "ms": d.get("ms")})
    return pd.DataFrame(rows)


def page_review() -> None:
    st.header("Review queue")
    flash()
    if not run_id:
        st.info("Run an audit first.")
        return
    reviews = svc.list_reviews(run_id)
    if not reviews:
        st.success("Nothing is waiting for review in this audit. The report is ready under "
                   "**Findings & report**.")
        return
    st.write(f"**{len(reviews)}** finding(s) wait for an auditor's decision.")
    with st.expander("Why do findings wait here?"):
        st.markdown(REVIEW_RULES)
    st.dataframe(pd.DataFrame([{
        "Case": r["case_id"], "Red flag": flag_label(r["red_flag"]),
        "Risk": r["risk_level"] if r["is_finding"] else "none",
        "Confidence": r["confidence"], "Why it needs review": "; ".join(r["review_reasons"]),
    } for r in reviews]), hide_index=True, width="stretch",
        column_config={"Confidence": st.column_config.ProgressColumn(
            min_value=0.0, max_value=1.0, format="%.2f")})

    by_id = {r["review_id"]: r for r in reviews}
    if st.session_state.get("review_choice") not in by_id:  # reviewed, or another audit
        st.session_state.pop("review_choice", None)
    choice = st.selectbox(
        "Case to review", list(by_id),
        format_func=lambda rid: f"{by_id[rid]['case_id']} · {flag_label(by_id[rid]['red_flag'])}",
        key="review_choice",
    )
    detail = svc.get_review(choice)
    state = detail["state"]
    f = state.get("finding") or {}
    case_id = detail["case_id"]

    st.divider()
    st.subheader(f"{f.get('title') or 'Investigation incomplete'} ({case_id})")
    st.markdown(
        (risk_badge(f.get("risk_level")) if f.get("is_finding") else "**No breach found**")
        + f"&nbsp;&nbsp;{flag_label(f.get('red_flag'))} · confidence "
        f"{(f.get('confidence') or 0):.0%}", unsafe_allow_html=True)
    st.warning("Needs review: " + "; ".join(detail["review_reasons"]))
    g = state.get("guardrail") or {}
    if g and not g.get("passed"):
        st.error("Citation guardrail rejected this finding: " + "; ".join(g.get("problems", [])))

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Rationale**")
        st.write(f.get("rationale") or "-")
        st.markdown("**Policy basis**")
        cited_clauses = [c["ref"] for c in f.get("citations", []) if c["kind"] == "clause"]
        if not cited_clauses:
            st.caption("No policy clause cited.")
        for c in cited_clauses:
            chunk = svc.index.get(c)
            text = f"({chunk.policy_title}): {chunk.text}" if chunk else "(unknown clause)"
            st.markdown(f"- **{c}** {text}")
    with right:
        st.markdown("**Transactions**")
        txns = state.get("transactions") or []
        if txns:
            st.dataframe(pd.DataFrame([{
                "ID": t["txn_id"],
                "Date": t["booked_at"][:10],
                "EUR": t["amount_eur"],
                "Counterparty": t.get("vendor_id") or t.get("expense_category"),
                "Requested / approved": f"{t['requester_id']} / {t['approver_id']}",
                "Approved at": t["approved_at"][:16].replace("T", " "),
            } for t in txns]), hide_index=True, width="stretch",
                column_config={"EUR": st.column_config.NumberColumn(format="%.2f")})
    with st.expander("Facts the investigator found"):
        for fact in (state.get("investigation") or {}).get("facts", []):
            st.markdown(f"- {fact['statement']}")
    with st.expander("How the agents got here"):
        st.dataframe(_case_trace(case_id), hide_index=True, width="stretch")

    st.divider()
    st.subheader("Your decision")
    st.caption("**Approve**: the finding goes into the report as written. **Edit and approve**: "
               "correct risk, rationale or citations first; the citation guardrail checks the "
               "edit again. **Reject**: not a breach; the case is listed as cleared. Your name "
               "and comment are written to the decision log.")
    decision = st.radio("Decision", ["approve", "edit", "reject"], horizontal=True,
                        key=f"decision_{choice}",
                        format_func={"approve": "Approve", "edit": "Edit and approve",
                                     "reject": "Reject"}.get)
    reviewer = st.text_input("Your name", key="reviewer")
    comment = st.text_area("Comment (optional)", key=f"comment_{choice}")
    edited = None
    if decision == "edit":
        a, b = st.columns(2)
        is_finding = a.checkbox("This is a finding", value=bool(f.get("is_finding", True)),
                                key=f"e_is_{choice}")
        risk = b.selectbox("Risk", ["high", "medium", "low"],
                           index=["high", "medium", "low"].index(f.get("risk_level", "high")),
                           key=f"e_risk_{choice}")
        conf = st.slider("Confidence", 0.0, 1.0, float(f.get("confidence") or 0.9), 0.05,
                         key=f"e_conf_{choice}")
        title = st.text_input("Title", f.get("title") or "", key=f"e_title_{choice}")
        rationale = st.text_area("Rationale", f.get("rationale") or "", height=140,
                                 key=f"e_rat_{choice}")
        clause_opts = [c.clause_id for c in svc.index.chunks]
        cited = [c["ref"] for c in f.get("citations", []) if c["kind"] == "clause"]
        clauses = st.multiselect("Policy clauses", clause_opts,
                                 default=[c for c in cited if c in clause_opts],
                                 key=f"e_cl_{choice}")
        txn_opts = list(dict.fromkeys(state["case"]["txn_ids"] + (
            (state.get("investigation") or {}).get("related_txn_ids") or [])))
        cited_t = [c["ref"] for c in f.get("citations", []) if c["kind"] == "transaction"]
        txn_refs = st.multiselect("Transactions", txn_opts,
                                  default=[t for t in cited_t if t in txn_opts] or
                                  state["case"]["txn_ids"], key=f"e_tx_{choice}")
        edited = Finding(
            case_id=case_id, is_finding=is_finding, red_flag=f.get("red_flag") or "anomaly",
            title=title or "Finding", risk_level=risk, confidence=conf, rationale=rationale,
            citations=[Citation(kind="clause", ref=c) for c in clauses]
            + [Citation(kind="transaction", ref=t) for t in txn_refs],
        )

    if st.button("Submit decision", type="primary", key="submit_review"):
        if not reviewer.strip():
            st.error("Enter your name: the decision log records who decided.")
            return
        try:
            out = svc.submit_review(choice, ReviewDecision(
                decision=decision, reviewer=reviewer.strip(), comment=comment, finding=edited))
        except ServiceError as e:
            st.error(e.message + (": " + "; ".join(e.details) if e.details else ""))
            return
        st.session_state["flash"] = f"{case_id}: {STATUS_LABELS.get(out['status'], out['status'])}."
        st.rerun()

    if DEMO and len(reviews) > 1:
        with st.expander(f"Demo shortcut: approve the other {len(reviews) - 1} findings"):
            st.caption("In a real audit every finding is decided one by one. This shortcut only "
                       "gets a demo to the final report quickly; each approval is still logged "
                       "under your name. Findings that failed the citation guardrail are left "
                       "for you to edit or reject.")
            if st.button("Approve the rest", key="bulk_approve"):
                if not reviewer.strip():
                    st.error("Enter your name above first.")
                    return
                done = skipped = 0
                for rid in by_id:
                    if rid == choice:
                        continue
                    try:
                        svc.submit_review(rid, ReviewDecision(
                            decision="approve", reviewer=reviewer.strip(),
                            comment="approved with the demo shortcut"))
                        done += 1
                    except ServiceError:
                        skipped += 1
                st.session_state["flash"] = (f"Approved {done} findings"
                                             + (f"; {skipped} left for you" if skipped else "")
                                             + f". {case_id} is still open.")
                st.rerun()


def page_report() -> None:
    st.header("Findings & report")
    flash()
    if not run_id:
        st.info("Run an audit first.")
        return
    cases = svc.list_cases(run_id)
    df = pd.DataFrame([{
        "Case": c["case_id"], "Status": STATUS_LABELS.get(c["status"], c["status"]),
        "Red flag": flag_label(c["red_flag"]), "Finding": c["is_finding"],
        "Risk": c["risk_level"] if c["is_finding"] else "", "Clauses": ", ".join(c["clauses"]),
        "Transactions": ", ".join(c["txn_ids"]),
    } for c in cases])
    statuses = sorted(df.Status.unique()) if not df.empty else []
    chosen = st.multiselect("Show status", statuses, default=statuses, key="status_filter")
    st.dataframe(df[df.Status.isin(chosen)] if not df.empty else df, hide_index=True,
                 width="stretch")
    status_legend()

    st.subheader("Audit report")
    pending = sum(c["status"] == "awaiting_review" for c in cases)
    draft = False
    if pending:
        st.info(f"{pending} case(s) still wait for review, so the final report is not "
                "available yet. You can download a draft, marked as such, in the meantime.")
        st.button("Open the review queue", on_click=go_to, args=("Review queue",),
                  key="report_to_review")
        draft = st.toggle("Draft report", value=False, key="draft")
        if not draft:
            return
    try:
        rep = svc.report_data(run_id, draft=draft)
    except ServiceError as e:
        st.warning(e.message)
        return
    md = render_markdown(rep)
    c1, c2, c3 = st.columns(3)
    c1.metric("Findings", len(rep.findings))
    c2.metric("Amount involved", eur(rep.summary["amount_at_issue_eur"]))
    c3.metric("Log integrity", "passed" if rep.integrity.get("ok") else "FAILED")

    def logged(fmt: str):
        return lambda: svc.log.append(run_id, "ui", "report_downloaded",
                                      {"format": fmt, "draft": rep.draft})

    name = f"audit-report-{run_id}{'-draft' if rep.draft else ''}"
    d1, d2 = st.columns(2)
    d1.download_button("Download PDF", render_pdf(rep), f"{name}.pdf", "application/pdf",
                       type="primary", on_click=logged("pdf"), key="dl_pdf")
    d2.download_button("Download Markdown", md, f"{name}.md", "text/markdown",
                       on_click=logged("md"), key="dl_md")
    with st.expander("Preview", expanded=False):
        st.markdown(md)


def _summary(e: dict) -> str:
    d = e["details"]
    if e["action"] == "llm_call":
        r = d.get("response") or {}
        if r.get("tool_calls"):
            return f"{d['agent']} asked for " + ", ".join(t["name"] for t in r["tool_calls"])
        return f"{d['agent']} answered ({d.get('schema')})" if not d.get("error") else d["error"]
    parts = []
    if d.get("tool_calls"):
        parts.append("tools: " + ", ".join(c["tool"] for c in d["tool_calls"]))
    if d.get("clause_ids"):
        parts.append("clauses: " + ", ".join(d["clause_ids"]))
    if "passed" in d:
        parts.append("passed" if d["passed"] else "rejected: " + "; ".join(d.get("problems", [])))
    if d.get("override"):
        parts.append(f"override: {d['override']}")
    keys = ("route", "status", "decision", "reviewer", "comment", "reasons", "error", "cases",
            "format")
    parts += [f"{k}: {d[k]}" for k in keys if d.get(k) not in (None, [], "")]
    return " · ".join(str(p) for p in parts)


def page_log() -> None:
    st.header("Decision log")
    st.caption("Every model call, tool call, guardrail verdict and reviewer decision is "
               "appended here and never changed. Each entry stores the hash of the one before "
               "it, so editing or deleting any entry breaks the chain and the integrity check "
               "below fails (record keeping as in EU AI Act Art. 12).")
    if not run_id:
        st.info("Run an audit first.")
        return
    log = svc.decision_log(run_id)
    integ = log["integrity"]
    if integ["ok"]:
        st.success(f"Integrity check passed: the hash chain over all {integ['entries']:,} "
                   "entries is unbroken.")
    else:
        st.error(f"Integrity check FAILED at entry {integ['broken_at']}: the log was changed "
                 "after it was written.")
    entries = log["entries"]
    df = pd.DataFrame([{
        "#": e["seq"], "Time": e["ts"][11:23], "Case": e["case_id"] or "",
        "Actor": e["actor"], "Action": e["action"], "Summary": _summary(e),
    } for e in entries])
    a, b, c = st.columns([2, 2, 1])
    case_opts = ["all"] + sorted({x for x in df.Case if x})
    if st.session_state.get("log_case") not in case_opts:
        st.session_state.pop("log_case", None)
    case = a.selectbox("Case", case_opts, key="log_case")
    kinds = b.multiselect("Actor", ["agent", "system", "reviewer", "ui"],
                          default=["agent", "system", "reviewer", "ui"], key="log_kind")
    hide_calls = c.toggle("Hide model calls", value=True, key="log_hide")
    view = df[df.Actor.str.split(":").str[0].isin(kinds)]
    if case != "all":
        view = view[view.Case == case]
    if hide_calls:
        view = view[view.Action != "llm_call"]
    st.dataframe(view, hide_index=True, width="stretch", height=360)

    calls = [e for e in entries if e["action"] == "llm_call" and e["details"].get("usage")]
    if calls:
        st.subheader("Tokens by agent")
        tok = Counter()
        for e in calls:
            u = e["details"]["usage"]
            tok[e["details"]["agent"]] += u["prompt_tokens"] + u["completion_tokens"]
        st.altair_chart(charts.ranked_bars(pd.DataFrame(tok.items(), columns=["agent", "tokens"]),
                                           "agent", "tokens", value_title="Tokens"),
                        width="stretch", theme=None)

    if not view.empty:
        if st.session_state.get("log_seq") not in set(view["#"]):
            st.session_state.pop("log_seq", None)
        seq = st.selectbox("Entry details", view["#"].tolist(), key="log_seq")
        entry = next(e for e in entries if e["seq"] == seq)
        st.caption(f"hash {entry['hash'][:16]}… · previous {entry['prev_hash'][:16]}…")
        st.json(entry["details"], expanded=2)


GATED = [("screening_recall", "Screening recall"), ("correct_policy", "Correct policy"),
         ("red_flag_accuracy", "Red flag accuracy"), ("planted_confirmed", "Planted confirmed"),
         ("citation_validity", "Citation validity"), ("review_routing", "Review routing"),
         ("false_alarm_rate", "False alarm rate")]


def page_eval() -> None:
    from audit_copilot.evals import (
        EvalConfig,
        check,
        load_baseline,
        run_eval,
        write_jsonl,
        write_markdown,
    )

    st.header("Evaluation")
    flash()
    st.write("Runs the whole pipeline on fresh synthetic companies and scores it against the "
             "planted cases and the committed baseline.")
    with st.expander("What the metrics and the regression gate mean"):
        st.markdown(
            "- **Screening recall**: planted cases the rules or the anomaly model flag.\n"
            "- **Correct policy**: planted cases whose finding cites the planted clause.\n"
            "- **Red flag accuracy**: planted cases with the right red flag.\n"
            "- **Planted confirmed**: planted cases reported as findings, not cleared.\n"
            "- **Citation validity**: findings whose every cited clause and transaction "
            "exists.\n"
            "- **Review routing**: high-risk or guardrail-rejected findings sent to a human.\n"
            "- **False alarm rate**: cases never planted that are reported as findings "
            "(at most 10%).\n\n"
            "The **regression gate** requires 100% on every metric above (except false alarms) "
            "on every seed, and every planted case found with its expected clause. CI runs the "
            "same gate, so a prompt, model or rule change that misses a case is stopped before "
            "deployment.")
    seeds_txt = st.text_input("Seeds", "7 42 2026", key="eval_seeds")
    if st.button("Run evaluation", type="primary", key="run_eval"):
        try:
            seeds = [int(x) for x in seeds_txt.split()]
        except ValueError:
            st.error("Seeds must be whole numbers separated by spaces.")
            return
        with st.spinner(f"Evaluating {len(seeds)} seed(s) with the {svc.llm.name} model..."):
            result = run_eval(svc.llm, svc.index, EvalConfig(seeds=seeds))
            gate = check(result, load_baseline(BASELINE)) if BASELINE.exists() else None
            EVAL_DIR.mkdir(parents=True, exist_ok=True)
            payload = result.to_dict()
            if gate is not None:
                payload["gate"] = gate.to_dict()
            (EVAL_DIR / "eval_metrics.json").write_text(json.dumps(payload, indent=2))
            write_jsonl(result, EVAL_DIR / "eval_cases.jsonl")
            write_markdown(result, gate, EVAL_DIR / "eval_report.md")
        st.session_state["flash"] = "Evaluation finished."
        st.rerun()

    path = EVAL_DIR / "eval_metrics.json"
    if not path.exists():
        st.info("No evaluation results yet. Run one above, or run `audit-copilot eval`.")
        return
    res = json.loads(path.read_text())
    gate = res.get("gate")
    if gate is None:
        st.info("No baseline found, so only the metrics are shown.")
    elif gate["passed"]:
        st.success("Regression gate passed: every planted case is found with its expected "
                   "clause and every metric meets its threshold.")
    else:
        st.error("Regression gate failed:\n\n" + "\n".join(f"- {x}" for x in gate["failures"]))
    for w in (gate or {}).get("warnings", []):
        st.warning(w)

    agg = res["aggregate"]
    st.caption(f"Model: {res['llm']} · seeds {', '.join(str(s['seed']) for s in res['seeds'])} "
               "· worst seed shown")
    cols = st.columns(len(GATED))
    for col, (key, label) in zip(cols, GATED, strict=True):
        worst = agg.get(key, {}).get("max" if key == "false_alarm_rate" else "min")
        col.metric(label, "n/a" if worst is None else f"{worst:.0%}")

    rows = []
    for s in res["seeds"]:
        m = s["metrics"]
        rows.append({"Seed": s["seed"], **{label: m.get(key) for key, label in GATED},
                     "Cases": m["cases"], "Tokens": m["tokens_per_audit"],
                     "Seconds": m["seconds_per_audit"]})
    pct = {label: st.column_config.NumberColumn(format="percent") for _, label in GATED}
    pct["Tokens"] = st.column_config.NumberColumn(format="localized")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config=pct)

    left, right = st.columns(2)
    with left:
        st.subheader("Tokens per audit")
        tok = pd.DataFrame([{"seed": f"seed {s['seed']}",
                             "tokens": s["metrics"]["tokens_per_audit"]} for s in res["seeds"]])
        st.altair_chart(charts.ranked_bars(tok, "seed", "tokens", value_title="Tokens"),
                        width="stretch", theme=None)
    with right:
        st.subheader("Misses")
        misses = [f"seed {s['seed']}: {m}" for s in res["seeds"] for m in s["misses"]]
        st.write("\n".join(f"- {m}" for m in misses) if misses else "None.")
    cases_file = EVAL_DIR / "eval_cases.jsonl"
    if cases_file.exists():
        st.download_button("Download eval cases (JSONL)", cases_file.read_bytes(),
                           "eval_cases.jsonl", "application/jsonl", key="dl_eval")


{
    "Overview": page_overview,
    "Run audit": page_run,
    "Review queue": page_review,
    "Findings & report": page_report,
    "Decision log": page_log,
    "Evaluation": page_eval,
}[page]()
