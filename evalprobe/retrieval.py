"""Information Retrieval and RAG context evaluation metrics."""

from __future__ import annotations

import math
import re
from typing import Iterable, Mapping, Sequence

from evalprobe.errors import MetricInputError
from evalprobe.models import RetrievalCase

_WORD_RE = re.compile(r"\w+")


def _validate_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise MetricInputError(f"k must be a positive integer, got {k!r}")
    return k


def _dedupe_preserve_order(items: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        key = str(item)
        if key not in seen:
            seen.add(key)
            ordered.append(key)
    return tuple(ordered)


def normalize_relevance_map(relevant: Mapping[str, float] | Sequence[str]) -> dict[str, float]:
    """Normalize binary sequence or graded mapping relevance annotations."""
    if isinstance(relevant, Mapping):
        out: dict[str, float] = {}
        for doc_id, raw_grade in relevant.items():
            if isinstance(raw_grade, bool):
                grade = 1.0 if raw_grade else 0.0
            else:
                grade = float(raw_grade)
            if math.isnan(grade) or math.isinf(grade) or grade < 0.0:
                raise MetricInputError(
                    f"Relevance grade for {doc_id!r} must be finite and >= 0, got {raw_grade!r}"
                )
            out[str(doc_id)] = grade
        return out
    return {str(doc_id): 1.0 for doc_id in relevant}


def _positive_relevant_ids(rel_map: Mapping[str, float]) -> set[str]:
    return {doc_id for doc_id, grade in rel_map.items() if grade > 0.0}


def recall_at_k(
    retrieved: Sequence[str],
    relevant: Mapping[str, float] | Sequence[str],
    k: int,
) -> float:
    """Fraction of all positive-relevance documents found in the top-k unique results."""
    cutoff = _validate_k(k)
    rel_map = normalize_relevance_map(relevant)
    pos_ids = _positive_relevant_ids(rel_map)
    if not pos_ids:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved)[:cutoff]
    hits = sum(1 for doc_id in top_k if doc_id in pos_ids)
    return hits / len(pos_ids)


def precision_at_k(
    retrieved: Sequence[str],
    relevant: Mapping[str, float] | Sequence[str],
    k: int,
) -> float:
    """Fraction of top-k slots occupied by unique positive-relevance documents."""
    cutoff = _validate_k(k)
    rel_map = normalize_relevance_map(relevant)
    pos_ids = _positive_relevant_ids(rel_map)
    top_k = _dedupe_preserve_order(retrieved)[:cutoff]
    hits = sum(1 for doc_id in top_k if doc_id in pos_ids)
    return hits / cutoff


def hit_rate_at_k(
    retrieved: Sequence[str],
    relevant: Mapping[str, float] | Sequence[str],
    k: int,
) -> float:
    """Binary indicator (1.0 or 0.0) of whether at least one relevant item appears in top-k."""
    cutoff = _validate_k(k)
    rel_map = normalize_relevance_map(relevant)
    pos_ids = _positive_relevant_ids(rel_map)
    top_k = _dedupe_preserve_order(retrieved)[:cutoff]
    return 1.0 if any(doc_id in pos_ids for doc_id in top_k) else 0.0


def reciprocal_rank(
    retrieved: Sequence[str],
    relevant: Mapping[str, float] | Sequence[str],
    k: int | None = None,
) -> float:
    """Reciprocal of the 1-based rank of the first relevant document (or 0.0)."""
    rel_map = normalize_relevance_map(relevant)
    pos_ids = _positive_relevant_ids(rel_map)
    ordered = _dedupe_preserve_order(retrieved)
    if k is not None:
        ordered = ordered[: _validate_k(k)]
    for rank, doc_id in enumerate(ordered, start=1):
        if doc_id in pos_ids:
            return 1.0 / rank
    return 0.0


def average_precision_at_k(
    retrieved: Sequence[str],
    relevant: Mapping[str, float] | Sequence[str],
    k: int,
) -> float:
    """Average Precision@k normalized by min(|relevant|, k)."""
    cutoff = _validate_k(k)
    rel_map = normalize_relevance_map(relevant)
    pos_ids = _positive_relevant_ids(rel_map)
    if not pos_ids:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved)[:cutoff]
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(top_k, start=1):
        if doc_id in pos_ids:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / min(len(pos_ids), cutoff)


def dcg_at_k(
    retrieved: Sequence[str],
    relevant: Mapping[str, float] | Sequence[str],
    k: int,
    *,
    gain_mode: str = "exp",
) -> float:
    """Discounted Cumulative Gain at rank k using 'exp' (2^g - 1) or 'linear' (g) gain."""
    cutoff = _validate_k(k)
    if gain_mode not in {"exp", "linear"}:
        raise MetricInputError(f"gain_mode must be 'exp' or 'linear', got {gain_mode!r}")
    rel_map = normalize_relevance_map(relevant)
    top_k = _dedupe_preserve_order(retrieved)[:cutoff]
    total = 0.0
    for idx, doc_id in enumerate(top_k):
        grade = rel_map.get(doc_id, 0.0)
        if grade > 0.0:
            gain = (2.0**grade - 1.0) if gain_mode == "exp" else grade
            total += gain / math.log2(idx + 2.0)
    return total


def ndcg_at_k(
    retrieved: Sequence[str],
    relevant: Mapping[str, float] | Sequence[str],
    k: int,
    *,
    gain_mode: str = "exp",
) -> float:
    """Normalized Discounted Cumulative Gain at rank k."""
    cutoff = _validate_k(k)
    rel_map = normalize_relevance_map(relevant)
    ideal_grades = sorted((g for g in rel_map.values() if g > 0.0), reverse=True)[:cutoff]
    if not ideal_grades:
        return 0.0
    idcg = sum(
        ((2.0**g - 1.0) if gain_mode == "exp" else g) / math.log2(idx + 2.0)
        for idx, g in enumerate(ideal_grades)
    )
    if idcg <= 0.0:
        return 0.0
    return dcg_at_k(retrieved, rel_map, cutoff, gain_mode=gain_mode) / idcg


def _chunk_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _chunks_match(chunk_a: str, chunk_b: str, min_token_f1: float) -> bool:
    toks_a = _chunk_tokens(chunk_a)
    toks_b = _chunk_tokens(chunk_b)
    if not toks_a and not toks_b:
        return True
    if not toks_a or not toks_b:
        return False
    set_a = set(toks_a)
    set_b = set(toks_b)
    overlap = len(set_a & set_b)
    if overlap == 0:
        return False
    # Exact containment of a short gold span inside a larger retrieved chunk counts as a match.
    if set_a.issubset(set_b) or set_b.issubset(set_a):
        return True
    f1 = (2.0 * overlap) / (len(set_a) + len(set_b))
    return f1 >= min_token_f1


def context_precision_recall(
    retrieved_contexts: Sequence[str],
    gold_contexts: Sequence[str],
    *,
    min_token_f1: float = 0.5,
) -> dict[str, float]:
    """Evaluate RAG context precision and context recall against gold evidence passages."""
    if not (0.0 <= min_token_f1 <= 1.0):
        raise MetricInputError(f"min_token_f1 must be in [0, 1], got {min_token_f1!r}")
    if not gold_contexts and not retrieved_contexts:
        return {"context_precision": 1.0, "context_recall": 1.0, "context_f1": 1.0}
    if not gold_contexts or not retrieved_contexts:
        return {"context_precision": 0.0, "context_recall": 0.0, "context_f1": 0.0}

    matched_ret = sum(
        1
        for ret in retrieved_contexts
        if any(_chunks_match(ret, gold, min_token_f1) for gold in gold_contexts)
    )
    matched_gold = sum(
        1
        for gold in gold_contexts
        if any(_chunks_match(ret, gold, min_token_f1) for ret in retrieved_contexts)
    )
    prec = matched_ret / len(retrieved_contexts)
    rec = matched_gold / len(gold_contexts)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {
        "context_precision": prec,
        "context_recall": rec,
        "context_f1": f1,
    }


def evaluate_retrieval_case(
    case: RetrievalCase,
    *,
    ks: Sequence[int] = (1, 3, 5, 10),
    gain_mode: str = "exp",
) -> dict[str, float]:
    """Compute all retrieval metrics for a single RetrievalCase."""
    cutoffs = tuple(_validate_k(k) for k in ks)
    scores: dict[str, float] = {"mrr": reciprocal_rank(case.retrieved, case.relevant)}
    for k in cutoffs:
        scores[f"recall@{k}"] = recall_at_k(case.retrieved, case.relevant, k)
        scores[f"precision@{k}"] = precision_at_k(case.retrieved, case.relevant, k)
        scores[f"hit_rate@{k}"] = hit_rate_at_k(case.retrieved, case.relevant, k)
        scores[f"map@{k}"] = average_precision_at_k(case.retrieved, case.relevant, k)
        scores[f"ndcg@{k}"] = ndcg_at_k(case.retrieved, case.relevant, k, gain_mode=gain_mode)
    return scores


def evaluate_retrieval_batch(
    cases: Sequence[RetrievalCase],
    *,
    ks: Sequence[int] = (1, 3, 5, 10),
    gain_mode: str = "exp",
) -> tuple[dict[str, float], list[dict[str, object]]]:
    """Evaluate a batch of retrieval cases and return macro-averaged and per-case metrics."""
    if not cases:
        raise MetricInputError("Cannot evaluate an empty retrieval batch")
    per_case: list[dict[str, object]] = []
    totals: dict[str, float] = {}
    for case in cases:
        case_scores = evaluate_retrieval_case(case, ks=ks, gain_mode=gain_mode)
        per_case.append({"case_id": case.case_id, **case_scores})
        for key, value in case_scores.items():
            totals[key] = totals.get(key, 0.0) + value
    n = len(cases)
    aggregate = {key: val / n for key, val in totals.items()}
    return aggregate, per_case
