"""Command-line interface for glosseval."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections.abc import Sequence
from typing import Any

from . import __version__, audit, calibrate, check_splits, risk_curve, split_lexemes, usage
from .io import load_records


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        with contextlib.suppress(Exception):
            sys.stdout.reconfigure(encoding="utf-8")


def _emit(obj: Any, pretty: bool = False) -> None:
    indent = 2 if pretty else None
    print(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=indent))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="glosseval",
        description="Context-sensitive glossary and terminology evaluation toolkit.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output with indentation.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_audit = sub.add_parser("audit", help="Compute AUROC, context-pair accuracy, and rates.")
    p_audit.add_argument("file", help="Input CSV or JSONL file.")
    p_audit.add_argument("--threshold", type=float, default=0.5, help="Acceptance threshold.")
    p_audit.add_argument(
        "--same-fold",
        action="store_true",
        help="Restrict pairwise comparisons to matching outer_test_fold/fold.",
    )

    p_usage = sub.add_parser("usage", help="Compare term realization between two translations.")
    p_usage.add_argument("file", help="Input CSV or JSONL file.")

    p_split = sub.add_parser("split", help="Generate leakage-free lexeme-grouped k-fold splits.")
    p_split.add_argument("file", help="Input CSV or JSONL file.")
    p_split.add_argument("-k", "--folds", type=int, default=5, help="Number of folds (default: 5).")
    p_split.add_argument("--seed", type=int, default=20260807, help="Deterministic hash seed.")

    p_check = sub.add_parser("check", help="Check a split file for term or item leakage.")
    p_check.add_argument("file", help="Input CSV or JSONL file with fold column.")

    p_cal = sub.add_parser("calibrate", help="Calibrate score threshold on dev and evaluate test.")
    p_cal.add_argument("dev", help="Development CSV or JSONL file.")
    p_cal.add_argument("test", help="Held-out test CSV or JSONL file.")
    p_cal.add_argument(
        "--budget",
        type=float,
        default=0.1,
        help="Maximum development false-accept rate (default: 0.1).",
    )

    p_curve = sub.add_parser("curve", help="Compute risk-coverage curve across all thresholds.")
    p_curve.add_argument("file", help="Input CSV or JSONL file.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.cmd == "split":
            rows = load_records(args.file)
            for row in split_lexemes(rows, k=args.folds, seed=args.seed):
                _emit(row, pretty=False)
        elif args.cmd == "audit":
            _emit(audit(load_records(args.file), args.threshold, args.same_fold), args.pretty)
        elif args.cmd == "usage":
            _emit(usage(load_records(args.file)), args.pretty)
        elif args.cmd == "check":
            _emit(check_splits(load_records(args.file)), args.pretty)
        elif args.cmd == "calibrate":
            _emit(
                calibrate(load_records(args.dev), load_records(args.test), args.budget),
                args.pretty,
            )
        elif args.cmd == "curve":
            _emit(risk_curve(load_records(args.file)), args.pretty)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
