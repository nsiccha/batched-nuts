"""NUTS for many chains at once in JAX, batched by gradient evaluation."""

from batched_nuts.branching import Branch, Branching, BranchOrigin, Parent
from batched_nuts.charted import ChartedModule, charted_module
from batched_nuts.metric import MetricFactor
from batched_nuts.nuts import CheckedDensity, DensityCheckError, Draws, Jobs, sample
from batched_nuts.policy import (
    AdaptiveWindows,
    Centering,
    DiagonalAdaptation,
    FixedWindows,
    PooledStreaming,
    StructuredAdaptation,
)
from batched_nuts.stream import (
    BranchBatch,
    DrawBatch,
    LoweredStream,
    WarmupEvent,
    WindowEvidence,
    lower_sample_batches,
    sample_batches,
)
from batched_nuts.warmup import WarmupResult, warmup

__all__ = [
    "AdaptiveWindows",
    "Branch",
    "BranchBatch",
    "Branching",
    "BranchOrigin",
    "Centering",
    "ChartedModule",
    "CheckedDensity",
    "DensityCheckError",
    "Parent",
    "DiagonalAdaptation",
    "FixedWindows",
    "DrawBatch",
    "Draws",
    "Jobs",
    "LoweredStream",
    "MetricFactor",
    "PooledStreaming",
    "StructuredAdaptation",
    "WarmupEvent",
    "WarmupResult",
    "WindowEvidence",
    "charted_module",
    "lower_sample_batches",
    "sample",
    "sample_batches",
    "warmup",
]
