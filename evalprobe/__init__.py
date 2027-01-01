"""evalprobe: Zero-dependency AI, RAG, and LLM evaluation harness."""

from evalprobe.errors import (
    DatasetFormatError,
    EvalProbeError,
    MetricInputError,
    StoreError,
    ThresholdFailedError,
)
from evalprobe.models import (
    CalibrationSample,
    ComparisonResult,
    ConfidenceInterval,
    EvalSummary,
    GenerationCase,
    PairwiseVote,
    RetrievalCase,
    ThresholdRule,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CalibrationSample",
    "ComparisonResult",
    "ConfidenceInterval",
    "DatasetFormatError",
    "EvalProbeError",
    "EvalSummary",
    "GenerationCase",
    "MetricInputError",
    "PairwiseVote",
    "RetrievalCase",
    "StoreError",
    "ThresholdFailedError",
    "ThresholdRule",
]
