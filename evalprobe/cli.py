"""Command-line interface for evalprobe."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from evalprobe.errors import EvalProbeError, MetricInputError
from evalprobe.report import (
    format_agreement,
    format_arena,
    format_calibration,
    format_comparison,
    format_eval_summary,
    format_history,
)
from evalprobe.runner import (
    compare_datasets,
    evaluate_agreement_dataset,
    evaluate_suite,
    load_jsonl,
    parse_calibration_samples,
    parse_pairwise_votes,
    parse_threshold,
    write_demo_datasets,
)
from evalprobe.statistics import bradley_terry, expected_calibration_error
from evalprobe.store import EvalStore


def _parse_ks(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise MetricInputError("--k must specify at least one integer cutoff")
    try:
        return tuple(int(p) for p in parts)
    except ValueError as exc:
        raise MetricInputError(f"--k must be comma-separated integers, got {raw!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalprobe",
        description="Zero-dependency AI, RAG, and LLM evaluation harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Evaluate a JSONL retrieval, generation, or RAG dataset.")
    p_eval.add_argument("dataset", help="Path to JSONL evaluation file")
    p_eval.add_argument("--mode", default="auto", choices=["auto", "retrieval", "generation", "pairwise", "calibration"])
    p_eval.add_argument("--suite", default=None, help="Suite name override (default: dataset stem)")
    p_eval.add_argument("--model", default="candidate", help="Model or pipeline identifier")
    p_eval.add_argument("--k", default="1,3,5", help="Comma-separated retrieval cutoffs (default: 1,3,5)")
    p_eval.add_argument("--gain-mode", default="exp", choices=["exp", "linear"], help="DCG gain formulation")
    p_eval.add_argument("--threshold", action="append", default=[], help="Quality gate rule, e.g. 'ndcg@5>=0.75'")
    p_eval.add_argument("--save", action="store_true", help="Persist run summary and per-case scores to SQLite")
    p_eval.add_argument("--db", default="evalprobe.db", help="SQLite store path (default: evalprobe.db)")
    p_eval.add_argument("--run-id", default=None, help="Explicit run ID override")
    p_eval.add_argument("--format", default="table", choices=["table", "markdown", "json"])

    p_cmp = sub.add_parser("compare", help="Run paired bootstrap CI & permutation test comparing baseline vs candidate.")
    p_cmp.add_argument("baseline", help="Baseline JSONL dataset path")
    p_cmp.add_argument("candidate", help="Candidate JSONL dataset path")
    p_cmp.add_argument("--mode", default="auto", choices=["auto", "retrieval", "generation"])
    p_cmp.add_argument("--k", default="1,3,5", help="Comma-separated retrieval cutoffs")
    p_cmp.add_argument("--gain-mode", default="exp", choices=["exp", "linear"])
    p_cmp.add_argument("--alpha", type=float, default=0.05, help="Significance threshold (default: 0.05)")
    p_cmp.add_argument("--resamples", type=int, default=2000, help="Bootstrap/permutation resamples")
    p_cmp.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed")
    p_cmp.add_argument("--fail-on-regression", action="store_true", help="Exit 2 on statistically significant drop")
    p_cmp.add_argument("--format", default="table", choices=["table", "markdown", "json"])

    p_arena = sub.add_parser("arena", help="Fit Bradley-Terry Elo ratings from pairwise judge votes.")
    p_arena.add_argument("votes", help="Path to pairwise votes JSONL file")
    p_arena.add_argument("--prior", type=float, default=0.01, help="Symmetric Laplace prior pseudo-ties")
    p_arena.add_argument("--format", default="table", choices=["table", "markdown", "json"])

    p_cal = sub.add_parser("calibrate", help="Compute ECE, MCE, Brier score, and reliability bins.")
    p_cal.add_argument("samples", help="Path to calibration JSONL file")
    p_cal.add_argument("--bins", type=int, default=10, help="Number of confidence bins")
    p_cal.add_argument("--format", default="table", choices=["table", "markdown", "json"])

    p_agree = sub.add_parser("agree", help="Compute Cohen/Fleiss kappa and Spearman/Kendall rank correlation.")
    p_agree.add_argument("ratings", help="Path to annotation JSONL file")
    p_agree.add_argument("--weights", default=None, choices=["none", "linear", "quadratic"])
    p_agree.add_argument("--format", default="table", choices=["table", "markdown", "json"])

    p_hist = sub.add_parser("history", help="List saved evaluation runs from SQLite store.")
    p_hist.add_argument("--db", default="evalprobe.db", help="SQLite store path")
    p_hist.add_argument("--suite", default=None, help="Filter by suite name")
    p_hist.add_argument("--model", default=None, help="Filter by model name")
    p_hist.add_argument("--limit", type=int, default=20, help="Max runs to display")
    p_hist.add_argument("--format", default="table", choices=["table", "markdown", "json"])

    p_demo = sub.add_parser("init-demo", help="Generate sample JSONL evaluation suites in a target folder.")
    p_demo.add_argument("--out", default="./demo_evals", help="Output directory for sample datasets")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "eval":
            ks = _parse_ks(args.k)
            rules = tuple(parse_threshold(expr) for expr in args.threshold)
            summary = evaluate_suite(
                args.dataset,
                mode=args.mode,
                suite_name=args.suite,
                model_name=args.model,
                ks=ks,
                gain_mode=args.gain_mode,
                thresholds=rules,
                run_id=args.run_id,
            )
            if args.save:
                with EvalStore(args.db) as store:
                    store.save_run(summary)
            print(format_eval_summary(summary, fmt=args.format))
            return 0 if summary.gate_passed else 2

        if args.command == "compare":
            ks = _parse_ks(args.k)
            report = compare_datasets(
                args.baseline,
                args.candidate,
                mode=args.mode,
                ks=ks,
                gain_mode=args.gain_mode,
                alpha=args.alpha,
                n_resamples=args.resamples,
                seed=args.seed,
                fail_on_regression=args.fail_on_regression,
            )
            print(format_comparison(report, fmt=args.format))
            return 0 if report["gate_passed"] else 2

        if args.command == "arena":
            votes = parse_pairwise_votes(load_jsonl(args.votes))
            result = bradley_terry(votes, prior=args.prior)
            print(format_arena(result, fmt=args.format))
            return 0

        if args.command == "calibrate":
            samples = parse_calibration_samples(load_jsonl(args.samples))
            result = expected_calibration_error(samples, n_bins=args.bins)
            print(format_calibration(result, fmt=args.format))
            return 0

        if args.command == "agree":
            result = evaluate_agreement_dataset(args.ratings, weights=args.weights)
            print(format_agreement(result, fmt=args.format))
            return 0

        if args.command == "history":
            with EvalStore(args.db) as store:
                runs = store.list_runs(suite_name=args.suite, model_name=args.model, limit=args.limit)
            print(format_history(runs, fmt=args.format))
            return 0

        if args.command == "init-demo":
            paths = write_demo_datasets(args.out)
            print(f"Created {len(paths)} sample suites in {Path(args.out).resolve()}:")
            for name in sorted(paths):
                print(f"  - {name}")
            return 0

        parser.print_help()
        return 1
    except EvalProbeError as exc:
        print(f"evalprobe error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
