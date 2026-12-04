"""Command line: generate, screen, investigate, eval, serve, ui and databricks upload."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from audit_copilot.data import generate, load_sqlite, save_csv, save_sqlite
from audit_copilot.screening import evaluate, format_report, screen


def _generate(args: argparse.Namespace) -> int:
    ds = generate(
        args.seed,
        n_invoices=args.invoices,
        n_expenses=args.expenses,
        cases_per_flag=args.cases_per_flag,
    )
    out = Path(args.out)
    db = save_sqlite(ds, out / "audit.db")
    save_csv(ds, out)
    print(
        f"Wrote {len(ds.transactions)} transactions, {len(ds.vendors)} vendors, "
        f"{len(ds.employees)} employees and {ds.ground_truth.case_id.nunique()} planted cases "
        f"to {db}"
    )
    return 0


def _screen(args: argparse.Namespace) -> int:
    ds = load_sqlite(args.db)
    result = screen(ds.transactions, ds.vendors, contamination=args.contamination)
    out = Path(args.out) if args.out else Path(args.db).with_name("screening")
    out.mkdir(parents=True, exist_ok=True)
    result.candidates.to_csv(out / "candidates.csv", index=False)
    (out / "flags.json").write_text(
        json.dumps([asdict(f) for f in result.flags], indent=2), encoding="utf-8"
    )
    print(f"{len(result.flags)} rule flags, {len(result.candidates)} candidate transactions")
    print(f"Wrote {out / 'candidates.csv'} and {out / 'flags.json'}")

    if args.evaluate:
        metrics = evaluate(result, ds.ground_truth)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print()
        print(format_report(metrics))
        if args.min_recall is not None and metrics["recall"] < args.min_recall:
            print(f"\nRecall {metrics['recall']:.0%} is below {args.min_recall:.0%}")
            return 1
    return 0


def _investigate(args: argparse.Namespace) -> int:
    from audit_copilot.agents.cases import build_cases
    from audit_copilot.agents.runner import evaluate_findings, investigate
    from audit_copilot.graph import Deps
    from audit_copilot.llm import make_llm
    from audit_copilot.rag import PolicyIndex
    from audit_copilot.tools.sql import TransactionStore

    if args.source == "databricks":
        from audit_copilot.databricks.source import DatabricksSource

        source = DatabricksSource()
        print(f"Reading screening results and data from {source.describe()}...")
        cases = build_cases(source.screening())
        store = source.store
        ground_truth = source.ground_truth() if args.evaluate else None
        default_out = Path("data/findings")
    else:
        ds = load_sqlite(args.db)
        cases = build_cases(screen(ds.transactions, ds.vendors, contamination=args.contamination))
        store = TransactionStore.open(args.db)
        ground_truth = ds.ground_truth
        default_out = Path(args.db).with_name("findings")
    if args.case:
        cases = [c for c in cases if c.case_id in set(args.case)]
    if args.limit:
        cases = cases[: args.limit]
    if args.rules_only:
        cases = [c for c in cases if c.rules != ["anomaly"]]

    embedder = None
    if args.llm == "azure" and args.azure_embeddings:
        from audit_copilot.rag.embeddings import AzureOpenAIEmbedder

        embedder = AzureOpenAIEmbedder()
    deps = Deps(
        llm=make_llm(args.llm),
        store=store,
        index=PolicyIndex.from_folder(args.policies, embedder),
    )
    print(f"Investigating {len(cases)} cases with the {deps.llm.name} model...")
    results = investigate(cases, deps)

    out = Path(args.out) if args.out else default_out
    out.mkdir(parents=True, exist_ok=True)
    (out / "findings.json").write_text(
        json.dumps([r.to_dict() for r in results], indent=2, default=str), encoding="utf-8"
    )

    print(f"\n{'case':<10}{'red flag':<24}{'risk':<8}{'clauses':<18}{'ok':<4}review")
    for r in results:
        f = r.finding
        print(
            f"{r.case.case_id:<10}{(f.red_flag if f else '-'):<24}"
            f"{(f.risk_level if f and f.is_finding else 'none'):<8}"
            f"{(','.join(f.clause_refs()) if f else '-'):<18}"
            f"{'yes' if r.accepted else 'NO':<4}"
            f"{'; '.join(r.review_reasons) if r.needs_review else '-'}"
        )
    print(f"\nWrote {out / 'findings.json'}")

    if args.evaluate:
        m = evaluate_findings(results, ground_truth)
        (out / "agent_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        print(
            f"\nPlanted cases with the correct clause: {m['correct_policy']:.0%} "
            f"({m['planted_covered']}/{m['planted_cases']} investigated)\n"
            f"Findings with valid citations:        {m['citation_validity']:.0%}\n"
            f"Sent to human review:                 {m['sent_to_review']}/"
            f"{m['cases_investigated']}\n"
            f"Tokens:                               {m['tokens']:,}"
        )
        for miss in m["misses"]:
            print(f"  - {miss}")
    return 0


def _eval(args: argparse.Namespace) -> int:
    from audit_copilot.evals import (
        EvalConfig,
        check,
        load_baseline,
        make_baseline,
        run_eval,
        save_baseline,
        write_jsonl,
        write_markdown,
    )
    from audit_copilot.llm import make_llm
    from audit_copilot.rag import PolicyIndex

    cfg = EvalConfig(
        seeds=args.seeds,
        n_invoices=args.invoices,
        n_expenses=args.expenses,
        cases_per_flag=args.cases_per_flag,
        include_anomalies=not args.rules_only,
        price_in_eur_per_1m=args.price_in,
        price_out_eur_per_1m=args.price_out,
    )
    llm = make_llm(args.llm)
    print(f"Evaluating the {llm.name} model on seeds {', '.join(map(str, cfg.seeds))}...")
    result = run_eval(llm, PolicyIndex.from_folder(args.policies), cfg)

    gate = None
    if args.update_baseline:
        save_baseline(make_baseline(result), args.baseline)
        print(f"Baseline written to {args.baseline}; review the diff before committing.")
    elif Path(args.baseline).exists():
        gate = check(result, load_baseline(args.baseline))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = result.to_dict()
    if gate is not None:
        payload["gate"] = gate.to_dict()
    (out / "eval_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    n = write_jsonl(result, out / "eval_cases.jsonl")
    print()
    print(write_markdown(result, gate, out / "eval_report.md"))
    print(f"Wrote {out / 'eval_metrics.json'}, {out / 'eval_report.md'} and {n} cases to "
          f"{out / 'eval_cases.jsonl'}")
    if gate is not None and not gate.passed:
        print(f"\nRegression gate FAILED ({len(gate.failures)} problem(s))")
        return 1
    return 0


def _serve(args: argparse.Namespace) -> int:
    import os

    import uvicorn

    os.environ.setdefault("AUDIT_DB", args.db)
    os.environ.setdefault("AUDIT_SOURCE", args.source)
    os.environ.setdefault("AUDIT_STATE_DIR", args.state)
    os.environ.setdefault("AUDIT_LLM", args.llm)
    uvicorn.run("audit_copilot.api.main:app", host=args.host, port=args.port)
    return 0


def _ui(args: argparse.Namespace) -> int:
    import os
    import subprocess

    try:
        import streamlit  # noqa: F401
    except ImportError:
        print('The UI needs Streamlit: pip install -e ".[ui]"')
        return 1
    os.environ.setdefault("AUDIT_DB", args.db)
    os.environ.setdefault("AUDIT_SOURCE", args.source)
    os.environ.setdefault("AUDIT_STATE_DIR", args.state)
    os.environ.setdefault("AUDIT_LLM", args.llm)
    app = Path(__file__).resolve().parent / "ui" / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(args.port),
           "--theme.base", "light", "--theme.primaryColor", "#257de0",
           "--client.toolbarMode", "minimal", "--browser.gatherUsageStats", "false"]
    if args.headless:
        cmd += ["--server.headless", "true"]
    return subprocess.call(cmd)


def _databricks_upload(args: argparse.Namespace) -> int:
    from audit_copilot.databricks.upload import upload_dataset

    paths = upload_dataset(args.data)
    for p in paths:
        print(f"Uploaded {p}")
    print("Next: run the job `audit_copilot_pipeline` (databricks bundle run) or the notebooks "
          "in databricks/notebooks/ in order.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="audit-copilot")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="create synthetic data with planted red flags")
    g.add_argument("--out", default="data")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--invoices", type=int, default=1_500)
    g.add_argument("--expenses", type=int, default=900)
    g.add_argument("--cases-per-flag", type=int, default=3)
    g.set_defaults(func=_generate)

    s = sub.add_parser("screen", help="run rules and anomaly model over the store")
    s.add_argument("--db", default="data/audit.db")
    s.add_argument("--out", default=None, help="output folder (default: next to the db)")
    s.add_argument("--contamination", type=float, default=0.01)
    s.add_argument("--evaluate", action="store_true", help="score against ground truth")
    s.add_argument("--min-recall", type=float, default=None, help="fail below this recall")
    s.set_defaults(func=_screen)

    i = sub.add_parser("investigate", help="screen, then let the agents investigate each case")
    i.add_argument("--db", default="data/audit.db")
    i.add_argument("--source", choices=["local", "databricks"], default="local",
                   help="local SQLite + pandas screening, or the Databricks gold tables")
    i.add_argument("--llm", choices=["fake", "azure"], default="fake")
    i.add_argument("--azure-embeddings", action="store_true",
                   help="use Azure OpenAI embeddings for policy search (default: local TF-IDF)")
    i.add_argument("--policies", default=None, help="policy folder (default: ./policies)")
    i.add_argument("--out", default=None, help="output folder (default: next to the db)")
    i.add_argument("--contamination", type=float, default=0.01)
    i.add_argument("--case", action="append", help="only this case ID (repeatable)")
    i.add_argument("--limit", type=int, default=None, help="only the first N cases")
    i.add_argument("--rules-only", action="store_true", help="skip anomaly-only cases")
    i.add_argument("--evaluate", action="store_true", help="score against ground truth")
    i.set_defaults(func=_investigate)

    e = sub.add_parser("eval", help="evaluate the pipeline on several seeds against the baseline")
    e.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 2026])
    e.add_argument("--llm", choices=["fake", "azure"], default="fake")
    e.add_argument("--policies", default=None)
    e.add_argument("--invoices", type=int, default=1_500)
    e.add_argument("--expenses", type=int, default=900)
    e.add_argument("--cases-per-flag", type=int, default=3)
    e.add_argument("--rules-only", action="store_true", help="skip anomaly-only cases")
    e.add_argument("--baseline", default="evals/baseline.json")
    e.add_argument("--update-baseline", action="store_true",
                   help="write this run as the new baseline instead of checking against it")
    e.add_argument("--out", default="eval-results")
    e.add_argument("--price-in", type=float, default=0.0, help="EUR per 1M prompt tokens")
    e.add_argument("--price-out", type=float, default=0.0, help="EUR per 1M answer tokens")
    e.set_defaults(func=_eval)

    v = sub.add_parser("serve", help="run the API (docs at /docs)")
    v.add_argument("--db", default="data/audit.db")
    v.add_argument("--source", choices=["local", "databricks"], default="local")
    v.add_argument("--state", default="data/state", help="folder for runs, checkpoints, log")
    v.add_argument("--llm", choices=["fake", "azure"], default="fake")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8000)
    v.set_defaults(func=_serve)

    d = sub.add_parser("databricks", help="Databricks: upload the generated CSVs to the volume")
    dsub = d.add_subparsers(dest="databricks_command", required=True)
    du = dsub.add_parser("upload", help="upload data/*.csv to the Unity Catalog volume")
    du.add_argument("--data", default="data", help="folder written by `audit-copilot generate`")
    du.set_defaults(func=_databricks_upload)

    u = sub.add_parser("ui", help="open the Streamlit UI")
    u.add_argument("--db", default="data/audit.db")
    u.add_argument("--source", choices=["local", "databricks"], default="local",
                   help="start on the local file or on the Databricks tables")
    u.add_argument("--state", default="data/state")
    u.add_argument("--llm", choices=["fake", "azure"], default="fake")
    u.add_argument("--port", type=int, default=8501)
    u.add_argument("--headless", action="store_true", help="do not open a browser")
    u.set_defaults(func=_ui)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
