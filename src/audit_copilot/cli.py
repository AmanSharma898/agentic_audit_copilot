"""Command line: ``audit-copilot generate`` and ``audit-copilot screen``."""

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

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
