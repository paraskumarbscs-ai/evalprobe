"""Terminal table, Markdown, and JSON report formatters."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, Sequence

from evalprobe.errors import MetricInputError
from evalprobe.models import EvalSummary


def _validate_format(fmt: str) -> str:
    if fmt not in {"table", "markdown", "json"}:
        raise MetricInputError(f"format must be 'table', 'markdown', or 'json', got {fmt!r}")
    return fmt


def _render_grid(headers: Sequence[str], rows: Sequence[Sequence[str]], fmt: str) -> str:
    if fmt == "markdown":
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]
        for row in rows:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            if len(cell) > widths[idx]:
                widths[idx] = len(cell)

    def _fmt_row(cells: Sequence[str]) -> str:
        return " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells))

    sep = "-+-".join("-" * w for w in widths)
    out = [_fmt_row(headers), sep]
    for row in rows:
        out.append(_fmt_row(row))
    return "\n".join(out)


def _fmt_num(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


def format_eval_summary(summary: EvalSummary, *, fmt: str = "table") -> str:
    """Format an EvalSummary as terminal table, Markdown, or JSON."""
    _validate_format(fmt)
    if fmt == "json":
        return json.dumps(asdict(summary), indent=2, sort_keys=True)

    header = (
        f"EvalProbe Suite: {summary.suite_name} | Model: {summary.model_name} | "
        f"Mode: {summary.mode} | Samples: {summary.sample_count} | Run: {summary.run_id}"
    )
    rows = [[metric, _fmt_num(value)] for metric, value in sorted(summary.metrics.items())]
    grid = _render_grid(["Metric", "Score"], rows, fmt)

    status = "PASSED" if summary.gate_passed else "FAILED"
    parts = [f"## {header}" if fmt == "markdown" else header, "", grid, "", f"Gate Status: {status}"]
    if summary.gate_failures:
        parts.append("Gate Failures:")
        for fail in summary.gate_failures:
            parts.append(f"- {fail}")
    return "\n".join(parts)


def format_comparison(report: dict[str, Any], *, fmt: str = "table") -> str:
    """Format a paired A/B statistical comparison report."""
    _validate_format(fmt)
    if fmt == "json":
        return json.dumps(report, indent=2, sort_keys=True)

    rows: list[list[str]] = []
    for item in report["comparisons"]:
        rel = f"{item['relative_delta_pct']:+.2f}%" if item["relative_delta_pct"] is not None else "n/a"
        ci = f"[{item['ci_lower']:+.4f}, {item['ci_upper']:+.4f}]"
        sig = "yes" if item["significant"] else "no"
        rows.append(
            [
                str(item["metric"]),
                f"{item['baseline_mean']:.4f}",
                f"{item['candidate_mean']:.4f}",
                f"{item['delta']:+.4f} ({rel})",
                ci,
                f"{item['p_value']:.4f}",
                sig,
            ]
        )

    title = (
        f"Paired A/B Comparison ({report['mode']}, n={report['n_cases']}, alpha={report['alpha']:.2f})"
    )
    grid = _render_grid(
        ["Metric", "Baseline", "Candidate", "Delta", "Bootstrap CI", "p-value", "Sig"],
        rows,
        fmt,
    )
    lines = [f"## {title}" if fmt == "markdown" else title, "", grid]
    if report.get("mcnemar"):
        mc = report["mcnemar"]
        lines.extend(
            [
                "",
                f"McNemar ({mc['metric']}): baseline_only={mc['b_only_baseline']}, "
                f"candidate_only={mc['c_only_candidate']}, p={mc['p_value']:.4f} (exact={mc['exact']})",
            ]
        )
    if report["regressions"]:
        lines.extend(["", "Significant Regressions:"])
        for reg in report["regressions"]:
            lines.append(f"- {reg}")
    return "\n".join(lines)


def format_arena(bt_result: dict[str, Any], *, fmt: str = "table") -> str:
    """Format a Bradley-Terry pairwise arena leaderboard."""
    _validate_format(fmt)
    if fmt == "json":
        return json.dumps(bt_result, indent=2, sort_keys=True)

    rows = [
        [
            str(rank),
            str(row["model"]),
            f"{row['elo']:.1f}",
            f"{row['strength']:.3f}",
            f"{row['wins']}-{row['losses']}-{row['ties']}",
            f"{row['win_rate'] * 100.0:.1f}%",
        ]
        for rank, row in enumerate(bt_result["leaderboard"], start=1)
    ]
    title = (
        f"Bradley-Terry Arena Leaderboard (votes={bt_result['n_votes']}, "
        f"iters={bt_result['iterations']}, converged={bt_result['converged']})"
    )
    grid = _render_grid(["Rank", "Model", "Elo", "Strength", "W-L-T", "WinRate"], rows, fmt)
    return "\n".join([f"## {title}" if fmt == "markdown" else title, "", grid])


def format_calibration(cal_result: dict[str, Any], *, fmt: str = "table") -> str:
    """Format Expected Calibration Error (ECE/MCE/Brier) and reliability bins."""
    _validate_format(fmt)
    if fmt == "json":
        return json.dumps(cal_result, indent=2, sort_keys=True)

    rows = [
        [
            str(b["bin"]),
            str(b["count"]),
            f"{b['avg_confidence']:.4f}",
            f"{b['accuracy']:.4f}",
            f"{b['gap']:.4f}",
        ]
        for b in cal_result["bins"]
        if b["count"] > 0
    ]
    title = (
        f"Calibration Report (n={cal_result['n_samples']}, ECE={cal_result['ece']:.4f}, "
        f"MCE={cal_result['mce']:.4f}, Brier={cal_result['brier_score']:.4f})"
    )
    grid = _render_grid(["Confidence Bin", "Count", "Avg Conf", "Accuracy", "Gap"], rows, fmt)
    return "\n".join([f"## {title}" if fmt == "markdown" else title, "", grid])


def format_agreement(agree_result: dict[str, Any], *, fmt: str = "table") -> str:
    """Format inter-rater reliability and rank correlation statistics."""
    _validate_format(fmt)
    if fmt == "json":
        return json.dumps(agree_result, indent=2, sort_keys=True)

    rows = [[str(k), _fmt_num(v)] for k, v in agree_result.items()]
    title = "Inter-Rater Agreement & Judge Correlation"
    grid = _render_grid(["Statistic", "Value"], rows, fmt)
    return "\n".join([f"## {title}" if fmt == "markdown" else title, "", grid])


def format_history(runs: Sequence[dict[str, Any]], *, fmt: str = "table") -> str:
    """Format stored benchmark runs from SQLite."""
    _validate_format(fmt)
    if fmt == "json":
        return json.dumps(list(runs), indent=2, sort_keys=True)

    if not runs:
        return "No saved runs found."
    rows = []
    for run in runs:
        metrics = run["metrics"]
        preview = ", ".join(f"{k}={metrics[k]:.3f}" for k in sorted(metrics)[:3])
        rows.append(
            [
                str(run["run_id"]),
                str(run["created_at"]),
                str(run["suite_name"]),
                str(run["model_name"]),
                str(run["mode"]),
                str(run["sample_count"]),
                "PASS" if run["gate_passed"] else "FAIL",
                preview,
            ]
        )
    grid = _render_grid(
        ["Run ID", "Timestamp", "Suite", "Model", "Mode", "N", "Gate", "Key Metrics"],
        rows,
        fmt,
    )
    return "\n".join(["## Evaluation Run History" if fmt == "markdown" else "Evaluation Run History", "", grid])
