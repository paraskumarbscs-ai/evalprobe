"""Dataset loaders, suite evaluation orchestrator, threshold gates, and A/B comparator."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from evalprobe.errors import DatasetFormatError, MetricInputError
from evalprobe.models import (
    CalibrationSample,
    ComparisonResult,
    EvalSummary,
    GenerationCase,
    PairwiseVote,
    RetrievalCase,
    ThresholdRule,
)
from evalprobe.retrieval import context_precision_recall, evaluate_retrieval_batch
from evalprobe.statistics import (
    bradley_terry,
    cohens_kappa,
    compare_paired_metrics,
    expected_calibration_error,
    fleiss_kappa,
    kendall_tau_b,
    mcnemar_test,
    spearman_rho,
)
from evalprobe.text_metrics import (
    bleu_score,
    chrf_score,
    corpus_bleu,
    distinct_n,
    edit_similarity,
    exact_match,
    rouge_l,
    rouge_lsum,
    rouge_n,
    tfidf_cosine_batch,
    token_f1,
)

_THRESHOLD_RE = re.compile(r"^\s*([a-zA-Z0-9_@.\-]+)\s*(>=|<=|>|<)\s*([-+]?\d+(?:\.\d+)?)\s*$")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of JSON objects with line-numbered errors."""
    file_path = Path(path)
    if not file_path.is_file():
        raise DatasetFormatError(f"Dataset file not found: {file_path}")
    records: list[dict[str, Any]] = []
    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DatasetFormatError(f"Failed to read dataset {file_path}: {exc}") from exc

    for lineno, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise DatasetFormatError(f"{file_path}:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise DatasetFormatError(f"{file_path}:{lineno}: expected JSON object, got {type(obj).__name__}")
        records.append(obj)

    if not records:
        raise DatasetFormatError(f"Dataset file {file_path} is empty")
    return records


def detect_mode(records: Sequence[dict[str, Any]]) -> str:
    """Infer dataset evaluation mode from record keys."""
    sample = records[0]
    if "retrieved" in sample and "relevant" in sample:
        return "retrieval"
    if "prediction" in sample and ("reference" in sample or "references" in sample):
        return "generation"
    if "item_a" in sample and "item_b" in sample and "winner" in sample:
        return "pairwise"
    if "confidence" in sample and "correct" in sample:
        return "calibration"
    raise DatasetFormatError(
        "Unable to infer dataset mode; expected retrieval, generation, pairwise, or calibration schema"
    )


def parse_retrieval_cases(records: Sequence[dict[str, Any]]) -> list[RetrievalCase]:
    """Validate and convert JSON records into RetrievalCase objects."""
    cases: list[RetrievalCase] = []
    for idx, rec in enumerate(records, start=1):
        case_id = str(rec.get("id", rec.get("case_id", f"ret-{idx}")))
        retrieved = rec.get("retrieved")
        relevant = rec.get("relevant")
        if not isinstance(retrieved, list):
            raise DatasetFormatError(f"Record {idx} ({case_id}): 'retrieved' must be a list")
        if isinstance(relevant, list):
            rel_map = {str(doc): 1.0 for doc in relevant}
        elif isinstance(relevant, dict):
            try:
                rel_map = {str(k): float(v) for k, v in relevant.items()}
            except (TypeError, ValueError) as exc:
                raise DatasetFormatError(f"Record {idx} ({case_id}): invalid grade in 'relevant'") from exc
        else:
            raise DatasetFormatError(
                f"Record {idx} ({case_id}): 'relevant' must be a list or relevance mapping"
            )
        cases.append(
            RetrievalCase(
                case_id=case_id,
                retrieved=tuple(str(x) for x in retrieved),
                relevant=rel_map,
            )
        )
    return cases


def parse_generation_cases(records: Sequence[dict[str, Any]]) -> list[GenerationCase]:
    """Validate and convert JSON records into GenerationCase objects."""
    cases: list[GenerationCase] = []
    for idx, rec in enumerate(records, start=1):
        case_id = str(rec.get("id", rec.get("case_id", f"gen-{idx}")))
        if "prediction" not in rec or not isinstance(rec["prediction"], str):
            raise DatasetFormatError(f"Record {idx} ({case_id}): 'prediction' must be a string")
        if "references" in rec:
            raw_refs = rec["references"]
            if not isinstance(raw_refs, list) or not raw_refs or not all(isinstance(r, str) for r in raw_refs):
                raise DatasetFormatError(
                    f"Record {idx} ({case_id}): 'references' must be a non-empty list of strings"
                )
            refs = tuple(raw_refs)
        elif "reference" in rec and isinstance(rec["reference"], str):
            refs = (rec["reference"],)
        else:
            raise DatasetFormatError(
                f"Record {idx} ({case_id}): must provide 'reference' (str) or 'references' (list[str])"
            )
        ret_ctx = rec.get("retrieved_contexts", [])
        gold_ctx = rec.get("gold_contexts", [])
        if not isinstance(ret_ctx, list) or not isinstance(gold_ctx, list):
            raise DatasetFormatError(
                f"Record {idx} ({case_id}): 'retrieved_contexts' and 'gold_contexts' must be lists"
            )
        cases.append(
            GenerationCase(
                case_id=case_id,
                prediction=rec["prediction"],
                references=refs,
                retrieved_contexts=tuple(str(c) for c in ret_ctx),
                gold_contexts=tuple(str(c) for c in gold_ctx),
                metadata=dict(rec.get("metadata", {})),
            )
        )
    return cases


def parse_pairwise_votes(records: Sequence[dict[str, Any]]) -> list[PairwiseVote]:
    """Validate and convert JSON records into PairwiseVote objects."""
    votes: list[PairwiseVote] = []
    for idx, rec in enumerate(records, start=1):
        for field_name in ("item_a", "item_b", "winner"):
            if field_name not in rec or not isinstance(rec[field_name], str):
                raise DatasetFormatError(f"Record {idx}: '{field_name}' must be a string")
        votes.append(
            PairwiseVote(
                item_a=rec["item_a"],
                item_b=rec["item_b"],
                winner=rec["winner"].lower(),
                judge_id=str(rec.get("judge_id", "default")),
            )
        )
    return votes


def parse_calibration_samples(records: Sequence[dict[str, Any]]) -> list[CalibrationSample]:
    """Validate and convert JSON records into CalibrationSample objects."""
    samples: list[CalibrationSample] = []
    for idx, rec in enumerate(records, start=1):
        if "confidence" not in rec or "correct" not in rec:
            raise DatasetFormatError(f"Record {idx}: must include 'confidence' and 'correct'")
        if isinstance(rec["confidence"], bool) or not isinstance(rec["confidence"], (int, float)):
            raise DatasetFormatError(f"Record {idx}: 'confidence' must be numeric")
        if not isinstance(rec["correct"], bool):
            raise DatasetFormatError(f"Record {idx}: 'correct' must be boolean")
        samples.append(CalibrationSample(confidence=float(rec["confidence"]), correct=rec["correct"]))
    return samples


def parse_threshold(expr: str) -> ThresholdRule:
    """Parse a threshold expression like 'ndcg@5>=0.75' or 'ece<=0.10'."""
    match = _THRESHOLD_RE.match(expr)
    if not match:
        raise MetricInputError(
            f"Invalid threshold expression {expr!r}; expected format '<metric><op><value>', e.g. 'ndcg@5>=0.75'"
        )
    metric, op, target_raw = match.groups()
    return ThresholdRule(metric=metric, op=op, target=float(target_raw))


def evaluate_thresholds(
    metrics: dict[str, float],
    rules: Sequence[ThresholdRule],
) -> list[str]:
    """Evaluate threshold rules against summary metrics and return list of failure descriptions."""
    failures: list[str] = []
    for rule in rules:
        if rule.metric not in metrics:
            failures.append(f"metric '{rule.metric}' not found in evaluation summary")
            continue
        val = metrics[rule.metric]
        passed = (
            (rule.op == ">=" and val >= rule.target)
            or (rule.op == ">" and val > rule.target)
            or (rule.op == "<=" and val <= rule.target)
            or (rule.op == "<" and val < rule.target)
        )
        if not passed:
            failures.append(f"{rule.metric}={val:.4f} failed gate {rule.op} {rule.target:.4f}")
    return failures


def evaluate_generation_batch(
    cases: Sequence[GenerationCase],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Compute generation and optional RAG context metrics over a batch of GenerationCases."""
    if not cases:
        raise MetricInputError("Cannot evaluate an empty generation batch")

    predictions = [c.prediction for c in cases]
    references_list = [c.references for c in cases]
    tfidf_scores = tfidf_cosine_batch(predictions, references_list)
    has_contexts = any(c.gold_contexts or c.retrieved_contexts for c in cases)

    per_case: list[dict[str, Any]] = []
    totals: dict[str, float] = {}
    for case, tfidf_val in zip(cases, tfidf_scores):
        r1 = rouge_n(case.prediction, case.references, n=1)
        r2 = rouge_n(case.prediction, case.references, n=2)
        rl = rouge_l(case.prediction, case.references)
        rls = rouge_lsum(case.prediction, case.references)
        row: dict[str, Any] = {
            "case_id": case.case_id,
            "exact_match": exact_match(case.prediction, case.references),
            "token_f1": token_f1(case.prediction, case.references),
            "bleu": bleu_score(case.prediction, case.references),
            "rouge1_f1": r1["f1"],
            "rouge2_f1": r2["f1"],
            "rouge_l_f1": rl["f1"],
            "rouge_lsum_f1": rls["f1"],
            "chrf": chrf_score(case.prediction, case.references),
            "edit_similarity": edit_similarity(case.prediction, case.references),
            "tfidf_cosine": tfidf_val,
        }
        if has_contexts:
            ctx = context_precision_recall(case.retrieved_contexts, case.gold_contexts)
            row.update(ctx)
        per_case.append(row)
        for key, value in row.items():
            if key == "case_id":
                continue
            totals[key] = totals.get(key, 0.0) + float(value)

    n = len(cases)
    aggregate = {key: total / n for key, total in totals.items()}
    aggregate["corpus_bleu"] = corpus_bleu(predictions, references_list, smooth="epsilon")
    aggregate["distinct_1"] = distinct_n(predictions, n=1)
    aggregate["distinct_2"] = distinct_n(predictions, n=2)
    return aggregate, per_case


def evaluate_suite(
    dataset_path: str | Path,
    *,
    mode: str = "auto",
    suite_name: str | None = None,
    model_name: str = "candidate",
    ks: Sequence[int] = (1, 3, 5),
    gain_mode: str = "exp",
    thresholds: Sequence[ThresholdRule] = (),
    n_bins: int = 10,
    prior: float = 1e-3,
    run_id: str | None = None,
) -> EvalSummary:
    """Load a dataset file, execute the appropriate evaluation suite, and verify quality gates."""
    records = load_jsonl(dataset_path)
    resolved_mode = detect_mode(records) if mode == "auto" else mode
    resolved_suite = suite_name or Path(dataset_path).stem

    if resolved_mode == "retrieval":
        cases = parse_retrieval_cases(records)
        metrics, per_case = evaluate_retrieval_batch(cases, ks=ks, gain_mode=gain_mode)
    elif resolved_mode == "generation":
        cases = parse_generation_cases(records)
        metrics, per_case = evaluate_generation_batch(cases)
    elif resolved_mode == "pairwise":
        votes = parse_pairwise_votes(records)
        bt = bradley_terry(votes, prior=prior)
        top = bt["leaderboard"][0]
        metrics = {
            "top_elo": float(top["elo"]),
            "models": float(len(bt["leaderboard"])),
            "votes": float(bt["n_votes"]),
            "converged": 1.0 if bt["converged"] else 0.0,
        }
        per_case = [
            {
                "case_id": row["model"],
                "elo": row["elo"],
                "strength": row["strength"],
                "win_rate": row["win_rate"],
                "matches": row["matches"],
            }
            for row in bt["leaderboard"]
        ]
    elif resolved_mode == "calibration":
        samples = parse_calibration_samples(records)
        cal = expected_calibration_error(samples, n_bins=n_bins)
        accuracy = sum(1.0 for s in samples if s.correct) / len(samples)
        metrics = {
            "ece": float(cal["ece"]),
            "mce": float(cal["mce"]),
            "brier_score": float(cal["brier_score"]),
            "accuracy": accuracy,
        }
        per_case = [
            {
                "case_id": f"bin-{idx}",
                "bin": b["bin"],
                "count": b["count"],
                "avg_confidence": b["avg_confidence"],
                "accuracy": b["accuracy"],
                "gap": b["gap"],
            }
            for idx, b in enumerate(cal["bins"], start=1)
        ]
    else:
        raise MetricInputError(
            f"Unsupported mode {resolved_mode!r}; expected 'auto', 'retrieval', 'generation', 'pairwise', or 'calibration'"
        )

    failures = evaluate_thresholds(metrics, thresholds)
    resolved_run_id = run_id or uuid.uuid4().hex[:12]
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    return EvalSummary(
        run_id=resolved_run_id,
        suite_name=resolved_suite,
        model_name=model_name,
        mode=resolved_mode,
        sample_count=len(records),
        metrics=metrics,
        case_scores=tuple(per_case),
        gate_passed=(len(failures) == 0),
        gate_failures=tuple(failures),
        created_at=created_at,
    )


def compare_datasets(
    baseline_path: str | Path,
    candidate_path: str | Path,
    *,
    mode: str = "auto",
    ks: Sequence[int] = (1, 3, 5),
    gain_mode: str = "exp",
    alpha: float = 0.05,
    n_resamples: int = 2000,
    seed: int = 42,
    fail_on_regression: bool = False,
) -> dict[str, Any]:
    """Perform paired statistical comparison between baseline and candidate dataset runs."""
    base_summary = evaluate_suite(baseline_path, mode=mode, model_name="baseline", ks=ks, gain_mode=gain_mode)
    cand_summary = evaluate_suite(candidate_path, mode=mode, model_name="candidate", ks=ks, gain_mode=gain_mode)

    if base_summary.mode != cand_summary.mode:
        raise DatasetFormatError(
            f"Mode mismatch between baseline ({base_summary.mode}) and candidate ({cand_summary.mode})"
        )
    if base_summary.mode not in {"retrieval", "generation"}:
        raise MetricInputError(
            f"Paired dataset comparison supports 'retrieval' or 'generation', got {base_summary.mode!r}"
        )

    base_map = {str(item["case_id"]): item for item in base_summary.case_scores}
    cand_map = {str(item["case_id"]): item for item in cand_summary.case_scores}
    if set(base_map.keys()) != set(cand_map.keys()):
        missing_in_cand = sorted(set(base_map.keys()) - set(cand_map.keys()))[:5]
        missing_in_base = sorted(set(cand_map.keys()) - set(base_map.keys()))[:5]
        raise DatasetFormatError(
            f"Baseline and candidate case IDs differ (missing in candidate: {missing_in_cand}, missing in baseline: {missing_in_base})"
        )

    ordered_ids = [str(item["case_id"]) for item in base_summary.case_scores]
    metric_keys = [k for k in base_summary.case_scores[0].keys() if k != "case_id"]
    comparisons: list[ComparisonResult] = []
    regressions: list[str] = []

    for m_key in metric_keys:
        b_vec = [float(base_map[cid][m_key]) for cid in ordered_ids]
        c_vec = [float(cand_map[cid][m_key]) for cid in ordered_ids]
        comp = compare_paired_metrics(
            b_vec,
            c_vec,
            metric=m_key,
            alpha=alpha,
            n_resamples=n_resamples,
            seed=seed,
        )
        comparisons.append(comp)
        if comp.delta < 0.0 and comp.significant:
            regressions.append(
                f"{m_key}: {comp.baseline_mean:.4f} -> {comp.candidate_mean:.4f} "
                f"(delta={comp.delta:+.4f}, p={comp.p_value:.4f})"
            )

    binary_key = "exact_match" if base_summary.mode == "generation" else f"hit_rate@{ks[0]}"
    mcnemar: dict[str, Any] | None = None
    if binary_key in base_map[ordered_ids[0]]:
        b_pass = [float(base_map[cid][binary_key]) >= 0.5 for cid in ordered_ids]
        c_pass = [float(cand_map[cid][binary_key]) >= 0.5 for cid in ordered_ids]
        mcnemar = {"metric": binary_key, **mcnemar_test(b_pass, c_pass)}

    gate_passed = (len(regressions) == 0) if fail_on_regression else True
    return {
        "mode": base_summary.mode,
        "n_cases": len(ordered_ids),
        "alpha": alpha,
        "comparisons": [asdict(c) for c in comparisons],
        "mcnemar": mcnemar,
        "regressions": regressions,
        "gate_passed": gate_passed,
    }


def evaluate_agreement_dataset(
    dataset_path: str | Path,
    *,
    weights: str | None = None,
) -> dict[str, Any]:
    """Compute inter-rater agreement and rank correlation from a JSONL annotation dataset."""
    records = load_jsonl(dataset_path)
    first = records[0]
    if "rater_a" in first and "rater_b" in first:
        a_vals = [rec["rater_a"] for rec in records]
        b_vals = [rec["rater_b"] for rec in records]
        result: dict[str, Any] = {
            "schema": "paired_raters",
            "n_items": len(records),
            "cohens_kappa": cohens_kappa(a_vals, b_vals, weights=weights),
            "weights": weights or "none",
        }
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in a_vals + b_vals):
            fa = [float(v) for v in a_vals]
            fb = [float(v) for v in b_vals]
            result["spearman_rho"] = spearman_rho(fa, fb)
            result["kendall_tau_b"] = kendall_tau_b(fa, fb)
        return result

    if "counts" in first and isinstance(first["counts"], list):
        matrix = [list(rec["counts"]) for rec in records]
        return {
            "schema": "fleiss_counts",
            "n_items": len(records),
            "n_categories": len(matrix[0]),
            "fleiss_kappa": fleiss_kappa(matrix),
        }

    raise DatasetFormatError(
        "Agreement dataset must contain either ('rater_a', 'rater_b') or ('counts') per JSONL line"
    )


def write_demo_datasets(out_dir: str | Path) -> dict[str, Path]:
    """Write self-contained sample JSONL suites covering all evalprobe modes."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    rag_base = [
        {
            "id": "rag-1",
            "prediction": "B-Trees keep keys sorted on fixed disk pages.",
            "reference": "A B-Tree maintains sorted keys inside fixed-size disk pages for logarithmic lookups.",
            "retrieved_contexts": [
                "B-Trees store sorted keys across disk pages.",
                "Consistent hashing distributes cache keys across nodes.",
            ],
            "gold_contexts": [
                "B-Trees store sorted keys across disk pages.",
                "Each page lookup takes logarithmic time.",
            ],
        },
        {
            "id": "rag-2",
            "prediction": "CAP theorem links consistency and availability.",
            "reference": "Under a network partition, a distributed store trades off linearizable consistency against availability.",
            "retrieved_contexts": ["HTTP/2 multiplexes streams over TCP."],
            "gold_contexts": ["Under network partitions, distributed databases trade consistency for availability."],
        },
        {
            "id": "rag-3",
            "prediction": "Raft elects a leader via randomized election timeouts.",
            "reference": "Raft uses randomized election timeouts so candidates reach majority quorum without split votes.",
            "retrieved_contexts": [
                "Raft uses randomized election timeouts to avoid split votes.",
            ],
            "gold_contexts": [
                "Raft uses randomized election timeouts to avoid split votes.",
            ],
        },
        {
            "id": "rag-4",
            "prediction": "Write-ahead logs flush records before page mutation.",
            "reference": "Write-ahead logging persists redo records to durable storage prior to modifying data pages.",
            "retrieved_contexts": ["Write-ahead logging appends records before page writes."],
            "gold_contexts": ["Write-ahead logging appends records before page writes."],
        },
        {
            "id": "rag-5",
            "prediction": "Consistent hashing avoids full cache misses.",
            "reference": "Consistent hashing maps both servers and keys onto a hash ring to minimize key movement on node churn.",
            "retrieved_contexts": ["Consistent hashing places servers on a ring."],
            "gold_contexts": ["Consistent hashing maps servers and keys onto a hash ring to minimize remapping."],
        },
        {
            "id": "rag-6",
            "prediction": "Bloom filters answer set membership quickly.",
            "reference": "A Bloom filter tests set membership in constant time with zero false negatives and bounded false positives.",
            "retrieved_contexts": ["Bloom filters may have false positives."],
            "gold_contexts": ["A Bloom filter provides constant-time membership queries with zero false negatives."],
        },
    ]

    rag_cand = [
        {
            "id": "rag-1",
            "prediction": "A B-Tree keeps sorted keys inside fixed-size disk pages for logarithmic lookups.",
            "reference": "A B-Tree maintains sorted keys inside fixed-size disk pages for logarithmic lookups.",
            "retrieved_contexts": [
                "B-Trees store sorted keys across disk pages.",
                "Each page lookup takes logarithmic time.",
            ],
            "gold_contexts": [
                "B-Trees store sorted keys across disk pages.",
                "Each page lookup takes logarithmic time.",
            ],
        },
        {
            "id": "rag-2",
            "prediction": "During a network partition, a distributed store must choose between consistency and availability.",
            "reference": "Under a network partition, a distributed store trades off linearizable consistency against availability.",
            "retrieved_contexts": [
                "Under network partitions, distributed databases trade consistency for availability.",
            ],
            "gold_contexts": [
                "Under network partitions, distributed databases trade consistency for availability.",
            ],
        },
        {
            "id": "rag-3",
            "prediction": "Raft uses randomized election timeouts so candidates achieve majority quorum without split votes.",
            "reference": "Raft uses randomized election timeouts so candidates reach majority quorum without split votes.",
            "retrieved_contexts": [
                "Raft uses randomized election timeouts to avoid split votes.",
            ],
            "gold_contexts": [
                "Raft uses randomized election timeouts to avoid split votes.",
            ],
        },
        {
            "id": "rag-4",
            "prediction": "Write-ahead logging persists redo records to durable storage before mutating data pages.",
            "reference": "Write-ahead logging persists redo records to durable storage prior to modifying data pages.",
            "retrieved_contexts": ["Write-ahead logging appends records before page writes."],
            "gold_contexts": ["Write-ahead logging appends records before page writes."],
        },
        {
            "id": "rag-5",
            "prediction": "Consistent hashing maps servers and keys onto a hash ring to minimize key movement during node churn.",
            "reference": "Consistent hashing maps both servers and keys onto a hash ring to minimize key movement on node churn.",
            "retrieved_contexts": ["Consistent hashing maps servers and keys onto a hash ring to minimize remapping."],
            "gold_contexts": ["Consistent hashing maps servers and keys onto a hash ring to minimize remapping."],
        },
        {
            "id": "rag-6",
            "prediction": "A Bloom filter tests set membership in constant time with zero false negatives and bounded false positives.",
            "reference": "A Bloom filter tests set membership in constant time with zero false negatives and bounded false positives.",
            "retrieved_contexts": ["A Bloom filter provides constant-time membership queries with zero false negatives."],
            "gold_contexts": ["A Bloom filter provides constant-time membership queries with zero false negatives."],
        },
    ]

    retrieval = [
        {"id": "q1", "retrieved": ["d2", "d1", "d4", "d5"], "relevant": {"d1": 3, "d2": 1, "d9": 2}},
        {"id": "q2", "retrieved": ["d10", "d11", "d12"], "relevant": {"d11": 2, "d13": 1}},
        {"id": "q3", "retrieved": ["d3", "d6", "d7"], "relevant": {"d8": 2}},
        {"id": "q4", "retrieved": ["d20", "d21", "d22"], "relevant": {"d20": 3, "d22": 2}},
    ]

    arena = [
        {"item_a": "model-alpha", "item_b": "model-beta", "winner": "a", "judge_id": "j1"},
        {"item_a": "model-alpha", "item_b": "model-beta", "winner": "a", "judge_id": "j2"},
        {"item_a": "model-alpha", "item_b": "model-beta", "winner": "tie", "judge_id": "j3"},
        {"item_a": "model-alpha", "item_b": "model-gamma", "winner": "a", "judge_id": "j1"},
        {"item_a": "model-beta", "item_b": "model-gamma", "winner": "a", "judge_id": "j1"},
        {"item_a": "model-beta", "item_b": "model-gamma", "winner": "tie", "judge_id": "j2"},
        {"item_a": "model-gamma", "item_b": "model-alpha", "winner": "b", "judge_id": "j2"},
        {"item_a": "model-gamma", "item_b": "model-beta", "winner": "a", "judge_id": "j3"},
    ]

    calibration = [
        {"confidence": 0.92, "correct": True},
        {"confidence": 0.88, "correct": True},
        {"confidence": 0.85, "correct": False},
        {"confidence": 0.62, "correct": True},
        {"confidence": 0.55, "correct": False},
        {"confidence": 0.25, "correct": False},
    ]

    agreement = [
        {"rater_a": 3, "rater_b": 3},
        {"rater_a": 2, "rater_b": 2},
        {"rater_a": 1, "rater_b": 2},
        {"rater_a": 3, "rater_b": 3},
        {"rater_a": 0, "rater_b": 0},
        {"rater_a": 2, "rater_b": 1},
    ]

    files: dict[str, list[dict[str, Any]]] = {
        "rag_baseline.jsonl": rag_base,
        "rag_candidate.jsonl": rag_cand,
        "retrieval_eval.jsonl": retrieval,
        "arena_votes.jsonl": arena,
        "calibration_eval.jsonl": calibration,
        "rater_agreement.jsonl": agreement,
    }
    paths: dict[str, Path] = {}
    for filename, rows in files.items():
        p = target / filename
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        paths[filename] = p
    return paths
