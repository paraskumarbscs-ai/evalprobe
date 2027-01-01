"""Domain exceptions for evalprobe."""


class EvalProbeError(Exception):
    """Base exception for all evalprobe errors."""


class DatasetFormatError(EvalProbeError):
    """Raised when an input JSONL/JSON dataset is malformed or missing required fields."""


class MetricInputError(EvalProbeError):
    """Raised when metric inputs violate domain constraints (e.g. k <= 0 or mismatched lengths)."""


class ThresholdFailedError(EvalProbeError):
    """Raised when an evaluation suite fails configured quality or regression gates."""


class StoreError(EvalProbeError):
    """Raised when reading or writing the SQLite evaluation history store fails."""
