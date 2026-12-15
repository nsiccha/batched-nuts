"""Independent choices for fitting a diagonal metric and scheduling warmup."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from operator import index
from typing import Any

import numpy as np

SOURCES = ("selected", "eligible_selected", "nuts", "eligible_leaves")
CLOCKS = ("gradients", "transitions")


def _choice(name, value, choices):
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}.")


def _positive(value, name):
    if isinstance(value, bool) or index(value) < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return index(value)


@dataclass(frozen=True)
class DiagonalAdaptation:
    """Select metric evidence, estimator, initialization, memory and installation."""

    evidence: str = "nuts"
    estimator: str = "position_score"
    initial: str = "provided"
    memory: str = "window"
    update_interval: int | str = "window"
    switch_interval: int | str = "window"
    shrinkage: float = 3.0
    variance: str = "population"
    include_initial: bool = False
    update_clock: str = "transitions"
    switch_clock: str | None = None

    def __post_init__(self):
        _choice("evidence", self.evidence, SOURCES)
        _choice("variance", self.variance, ("population", "pre_update"))
        _validate_clocks(self.update_clock, self.switch_clock)
        _choice("estimator", self.estimator, ("position", "position_score", "fixed"))
        _choice("initial", self.initial, ("provided", "gradient"))
        _choice("memory", self.memory, ("window", "overlapping", "cumulative"))
        for name in ("update_interval", "switch_interval"):
            value = getattr(self, name)
            if value != "window":
                _positive(value, name)
        if self.memory == "cumulative" and self.switch_interval != "window":
            raise ValueError("A cumulative estimate keeps its history across switches.")
        if not isfinite(self.shrinkage) or self.shrinkage < 0:
            raise ValueError("shrinkage must be finite and nonnegative.")


@dataclass(frozen=True)
class FixedWindows:
    """Fit in each metric window and then tune only the step size in the final window."""

    metric_windows: tuple[int, ...] = (1000, 2000)
    final_window: int = 1000
    clock: str = "gradients"
    final_clock: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "metric_windows", tuple(self.metric_windows))
        self.lengths()

    def lengths(self):
        _validate_clocks(self.clock, self.final_clock)
        if not self.metric_windows:
            raise ValueError("Supply at least one metric window.")
        return tuple(
            _positive(v, "window budgets")
            for v in (*self.metric_windows, self.final_window)
        )


@dataclass(frozen=True)
class AdaptiveWindows:
    """End metric fitting when consecutive disjoint windows agree on diagonal shape."""

    first_window: int = 1000
    growth: int = 2
    tolerance: float = 2.0
    max_windows: int = 10
    final_window: int = 45
    clock: str = "gradients"
    final_clock: str | None = "transitions"
    evidence: str | None = None

    def __post_init__(self):
        _validate_clocks(self.clock, self.final_clock)
        _choice("evidence", self.evidence, (None, *SOURCES))
        _positive(self.first_window, "first_window")
        _positive(self.final_window, "final_window")
        _positive(self.growth, "growth")
        if index(self.max_windows) < 2:
            raise ValueError("max_windows must allow at least two disjoint metric windows.")
        if not isfinite(self.tolerance) or self.tolerance <= 1:
            raise ValueError("tolerance must be finite and greater than one.")

    def lengths(self):
        return tuple(
            index(self.first_window) * index(self.growth) ** i
            for i in range(self.max_windows)
        ) + (index(self.final_window),)


@dataclass(frozen=True, eq=False)
class Centering:
    """Location-scale effects whose partial centering PooledStreaming learns online.

    The density takes the chart as runtime data (`Jobs.chart`): in chart `c`, an array of
    `groups.shape`, the effect coordinates are `position[groups] = c * mu + z *
    exp(c * log_scale)`, where `c = 0` is noncentered and `c = 1` centered, and
    `prior(position)` returns `(mu, log_scale)`, each broadcastable to `groups.shape`, from
    the coordinates outside `groups`. Each effect's `c` targets the share of its spread
    that its data explain, evaluated at a population scale `z_low` standard deviations
    below the estimated one (the moment initializer's rule).
    """

    groups: Any
    prior: Callable
    z_low: float = 3.29

    def __post_init__(self):
        groups = np.array(self.groups)
        if groups.size == 0 or not np.issubdtype(groups.dtype, np.integer):
            raise ValueError("groups must be a nonempty integer index array.")
        if groups.min() < 0 or np.unique(groups).size != groups.size:
            raise ValueError("groups must hold distinct nonnegative coordinates.")
        groups.setflags(write=False)
        object.__setattr__(self, "groups", groups)
        if not callable(self.prior):
            raise TypeError("prior must be a function of the position.")
        if not isfinite(self.z_low) or self.z_low < 0:
            raise ValueError("z_low must be finite and nonnegative.")


@dataclass(frozen=True)
class PooledStreaming:
    """Adapt one diagonal metric and one step size for all chains, online, and start each
    chain sampling in the round in which it takes them, once both have stopped changing.

    Every round, the trajectories that end in any chain update moments of positions and
    gradients pooled about the common mean, and an estimate of the step size at which mean
    acceptance meets the target; each chain installs the current metric when its own
    trajectory ends. A trajectory implies a step size at most four times its own. While
    it warms up each chain runs its own step size, an average of what its own latest
    trajectories implied, and the pooled estimates take the evidence of the chains whose
    own step size is within a factor of four of the chains' median. The estimates
    settle in the first round in which each has stayed within a factor
    `tolerance` of its own lagged value while its evidence at least doubled, and its two
    standard errors (chains as independent clusters) are within that factor: for the
    metric, its coordinate scales (the change up to a common factor); and the step size.
    An estimate that moves by that factor or more restarts the evidence count and the
    lagged value. The chains that are pooled then take the shared estimates and start
    sampling, and so does a chain whose own step size is larger. A chain whose own step
    size is less than a quarter of the shared one keeps warming up with its own and takes
    them, unchanged, in the round in which it no longer is, so chains can start sampling
    in different rounds. At least two chains are required.
    `jitter` > 0 gives each warmup trajectory its own
    log-normal step size about the chain's own. `synchronize` > 0 scales the step
    size of a chain's next warmup trajectory by `exp(-synchronize * z)`, where `z` is its
    number of completed warmup transitions standardized across the warming chains and
    clipped to [-2, 2]: chains further along take smaller steps, so the chains' counts of
    completed transitions draw together. `centering` (a `Centering`) also learns each
    effect's partial centering from all chains and moves every chain to the pooled chart
    when its trajectory ends; the jobs then need a starting chart (`Jobs.chart`), and
    warmup returns the frozen one. The evidence must have doubled in every pooled chain,
    not only in the pool: each chain notes its completed transitions whenever an estimate
    moves, and warmup waits until every pooled chain has at least doubled that count.
    """

    tolerance: float = 1.1
    jitter: float = 0.0
    synchronize: float = 0.0
    centering: Centering | None = None

    def __post_init__(self):
        if not isfinite(self.tolerance) or self.tolerance <= 1:
            raise ValueError("tolerance must be finite and greater than one.")
        for name in ("jitter", "synchronize"):
            if not isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if self.centering is not None and not isinstance(self.centering, Centering):
            raise TypeError("centering must be a Centering.")

    def lengths(self):
        return (1,)  # one warmup phase, without a budget


def _validate_clocks(clock, final_clock):
    _choice("clock", clock, ("gradients", "transitions"))
    _choice("final_clock", final_clock, (None, "gradients", "transitions"))


@dataclass(frozen=True)
class StructuredAdaptation:
    """Fit three metric frames to a bounded sample of completed NUTS transitions."""

    score: str = "mean_product"
    capacity: int = 64
    max_reflections: int = 8

    def __post_init__(self):
        _choice("score", self.score, ("mean_product", "squared_log"))
        if _positive(self.capacity, "capacity") < 2:
            raise ValueError("capacity must allow at least two observations.")
        if isinstance(self.max_reflections, bool) or index(self.max_reflections) < 0:
            raise ValueError("max_reflections must be a nonnegative integer.")
