"""Core immutable data models for evaluation datasets, results, and gates."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RetrievalCase:
    """Single ranked retrieval evaluation item with binary or graded relevance."""

    case_id: str
    retrieved: tuple[str, ...]
    relevant: dict[str, float]


@dataclass(frozen=True)
class GenerationCase:
    """Single generation or RAG evaluation item."""

    case_id: str
    prediction: str
    references: tuple[str, ...]
    retrieved_contexts: tuple[str, ...] = ()
    gold_contexts: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PairwiseVote:
    """Single pairwise comparison judgment between two candidate models."""

    item_a: str
    item_b: str
    winner: str  # "a", "b", or "tie"
    judge_id: str = "default"


@dataclass(frozen=True)
class CalibrationSample:
    """Predicted confidence probability paired with binary correctness."""

    confidence: float
    correct: bool


@dataclass(frozen=True)
class ConfidenceInterval:
    """Bootstrap confidence interval summary."""

    mean: float
    lower: float
    upper: float
    confidence_level: float
    n_resamples: int


@dataclass(frozen=True)
class ComparisonResult:
    """Statistical A/B comparison for one metric between baseline and candidate."""

    metric: str
    baseline_mean: float
    candidate_mean: float
    delta: float
    relative_delta_pct: float | None
    ci_lower: float
    ci_upper: float
    p_value: float
    significant: bool
    test_name: str
    n_pairs: int


@dataclass(frozen=True)
class ThresholdRule:
    """Quality gate constraint evaluated against aggregate suite metrics."""

    metric: str
    op: str  # ">=", ">", "<=", "<"
    target: float


@dataclass(frozen=True)
class EvalSummary:
    """Complete result of evaluating a suite, suitable for storage and reporting."""

    run_id: str
    suite_name: str
    model_name: str
    mode: str
    sample_count: int
    metrics: dict[str, float]
    case_scores: tuple[dict[str, Any], ...]
    gate_passed: bool
    gate_failures: tuple[str, ...]
    created_at: str
