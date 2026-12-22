"""Metric and step-size adaptation, per chain or pooled over chains, batched by leapfrog
step."""

from dataclasses import fields
from functools import lru_cache, partial
from operator import index
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from batched_nuts.metric import MetricFactor
from batched_nuts.nuts import (
    CheckedDensity,
    Jobs,
    _advance,
    _assign,
    _assignment,
    _begin,
    _begin_next,
    _bind_shared_data,
    _check_max_depth,
    _check_uturn,
    _empty_lanes,
    _prepare_data,
    _prepare_queue,
    _raise_if_failed,
    _where,
)
from batched_nuts.policy import (
    AdaptiveWindows,
    DiagonalAdaptation,
    FixedWindows,
    PooledStreaming,
    StructuredAdaptation,
    _choice,
)
from batched_nuts.structured import _prepare_factor, _update_window, _window


class WarmupResult(NamedTuple):
    """Frozen sampling jobs and counts with shape (number of chains, number of windows)."""

    jobs: Jobs
    num_evaluations: np.ndarray
    num_transitions: np.ndarray
    num_divergences: np.ndarray


class Moments(NamedTuple):
    mean: Any
    var: Any


def _point(position, grad):
    mean = jnp.concatenate((position, grad))
    return Moments(mean, jnp.zeros_like(mean))


def _mix(old, new, p):
    """Centered moments of a mixture, including exact zero and unit probabilities."""
    delta = new.mean - old.mean
    mixed = Moments(
        old.mean + p * delta,
        (1 - p) * old.var + p * new.var + p * (1 - p) * delta**2,
    )
    return _where(p == 0, old, _where(p == 1, new, mixed))


class DualAveraging(NamedTuple):
    center: Any
    iteration: Any
    error_sum: Any
    log_average: Any


def _start_dual(step):
    log_step = jnp.log(step)
    return DualAveraging(log_step + jnp.log(10.0), jnp.int32(0), 0 * step, log_step)


def _dual(state, acceptance, target):
    t = state.iteration + 1
    error_sum = state.error_sum + target - acceptance
    log_step = (
        state.center - jnp.sqrt(t.astype(error_sum.dtype)) / (0.05 * (t + 10)) * error_sum
    )
    # Keep the step representable even after a long sequence of rejections.
    limits = jnp.finfo(state.log_average.dtype)
    log_step = jnp.clip(log_step, jnp.log(limits.tiny) + 1, jnp.log(limits.max) - 1)
    log_average = state.log_average + t.astype(error_sum.dtype) ** -0.75 * (
        log_step - state.log_average
    )
    return DualAveraging(state.center, t, error_sum, log_average), jnp.exp(log_step)


class Evidence(NamedTuple):
    moments: Moments
    weight: Any


class _StepEvents(NamedTuple):
    """Diagnostics for the most recent leapfrog, one row per lane after batching."""

    closed: Any
    divergent: Any
    phase: Any
    evaluations: Any
    transitions: Any
    divergences: Any
    stable: Any
    span: Any
    evidence: Evidence | None


def _empty_evidence(point):
    return Evidence(point, jnp.int32(0))


def _observe(state, observation, variance):
    """Add unit observations, using their conditional variance when supplied."""
    weight = state.weight + observation.weight
    p = observation.weight.astype(state.moments.mean.dtype) / jnp.maximum(weight, 1)
    old, new = state.moments, observation.moments
    if variance == "population":
        moments = _mix(old, new, p)
    else:
        # The pre-update-mean scatter used in nutpie adds (x - old_mean)^2.
        delta = new.mean - old.mean
        mixed = Moments(old.mean + p * delta, (1 - p) * old.var + p * (new.var + delta**2))
        moments = _where(p == 0, old, _where(p == 1, new, mixed))
    return Evidence(moments, weight)


class Indices(NamedTuple):
    left: Any
    right: Any
    subtree: Any
    selected: Any


class TreeEvidence(NamedTuple):
    subtree: Moments
    trajectory: Moments
    indices: Indices


class DiagonalState(NamedTuple):
    tree: TreeEvidence
    active: Evidence
    background: Evidence
    switch_work: Any
    update_work: Any
    window: Evidence
    last_shape: Any


class StreamFit(NamedTuple):
    """One lane's trajectory evidence and the batch's pooled estimates (PooledStreaming).

    `tree` and the `own_` fields belong to the lane: its current trajectory and its own
    share of the pooled sums, which give the estimates' standard errors with chains as
    independent clusters. Every other field holds the same value in every lane.
    """

    tree: TreeEvidence  # this lane's current trajectory
    moments: Moments  # of positions and gradients, pooled about the common mean
    weight: Any  # total weight of that evidence after forgetting
    count: Any  # total weight received, without forgetting: the evidence clock
    prior: Any  # log of the initial pooled inverse mass
    log_metric: Any  # the pooled log inverse mass to install
    metric_lag: Any  # log_metric smoothed on the logarithm of the evidence clock
    inverse_step: Any  # pooled estimate of 1 / step**2 at the target acceptance
    step_weight: Any
    step_count: Any  # trajectory ends received: the step-size clock
    log_step: Any  # the pooled log step size to install
    step_lag: Any
    metric_since: Any  # evidence clock when the metric last moved by tolerance or more
    step_since: Any  # step-size clock when the step size last did
    own_weight: Any  # this chain's evidence weight after forgetting
    own_moments: Moments  # this chain's centered moments, under the same forgetting
    own_reports: Any  # its trajectory ends after forgetting
    own_steps: Any  # its weighted contributions to inverse_step
    own_metric_since: Any  # its completed warmup transitions when the metric last moved
    own_step_since: Any  # and when the step size (or, with a Centering, the chart) did
    own_start: Any  # and when the step-size evidence last began: its step-size clock's zero
    own_step: Any  # this chain's own 1 / step**2, from its own latest trajectories
    anchor: Any  # the chains' median log own 1 / step**2 when the step evidence began
    settled: Any  # the pooled estimates have settled: chains with far smaller steps warm on
    # With a Centering, per effect (groups.shape), on the step-size clock; else None.
    chart: Any = None  # this lane's chart
    centering: Any = None  # the pooled chart to install
    centering_lag: Any = None
    location: Any = None  # pooled mean of the effects' prior locations
    score_sq: Any = None  # pooled mean square of the noncentered effects' scores
    scale_sq: Any = None  # pooled mean of the squared prior scales
    log_scale: Any = None  # pooled mean of the log prior scales
    log_scale_sq: Any = None  # pooled mean of their squares


# Weights of pooled evidence grow as (evidence clock)**_FORGETTING, so the estimate at
# clock t gives the first half of its evidence a weight of 2**-(_FORGETTING + 1).
_FORGETTING = 1.0
# A trajectory tests one step size. However completely it was accepted, it implies a step
# size at most _STEP_GROWTH times its own: full acceptance would imply an infinite one,
# and the first trajectories of chains that start far out are accepted in full. The same
# factor says which evidence is pooled: that of chains whose own step size is within it
# of the chains' median, taken while that median stayed within it of where it was.
_STEP_GROWTH = 4.0
# A warming chain runs its own step size: an average of the 1 / step**2 its trajectories
# implied, in which the latest counts _OWN_GAIN. A trajectory then moves the chain's step
# size by a factor between 0.5 (rejected outright) and 1.8 (accepted in full).
_OWN_GAIN = 0.75
_BISECTIONS = 32  # of the range of the chains' values, for their median
# Folded into a transition's key to draw PooledStreaming's `jitter` of its step size;
# distinct from the sampling step jitter's tag (`nuts._STEP_JITTER_TAG`).
_WARMUP_JITTER_TAG = 0x7A11
# What PooledStreaming reads of a DiagonalAdaptation. It updates its pooled estimates
# every round from all their history, so it has no use for the other fields.
_POOLED_FIELDS = ("evidence", "estimator", "initial", "shrinkage")


class Adaptation(NamedTuple):
    step: Any
    metric: Any
    dual: DualAveraging
    symmetric_sum: Any
    fit: Any
    phase: Any
    failed: Any
    evaluations: Any
    transitions: Any
    divergences: Any


def _initial(
    position,
    grad,
    step,
    metric,
    n_windows,
    include_initial=False,
    policy=None,
    streaming=False,
    chart=None,
):
    zero = jnp.int32(0)
    if isinstance(policy, StructuredAdaptation):
        fit = _window(metric, policy.capacity)
    elif streaming:
        # Per lane here; _start_stream replaces the pooled fields by batch values.
        point = _point(position, grad)
        none = jnp.zeros((), position.dtype)
        log_metric, log_step = jnp.log(metric), jnp.log(step)
        fit = StreamFit(
            tree=TreeEvidence(point, point, Indices(zero, zero, zero, zero)),
            moments=Moments(point.mean, jnp.zeros_like(point.mean)),
            weight=none,
            count=none,
            prior=log_metric,
            log_metric=log_metric,
            metric_lag=log_metric,
            inverse_step=none,
            step_weight=none,
            step_count=none,
            log_step=log_step,
            step_lag=log_step,
            metric_since=none,
            step_since=none,
            own_weight=none,
            own_moments=point,
            own_reports=none,
            own_steps=none,
            own_metric_since=jnp.zeros((), jnp.int32),
            own_step_since=jnp.zeros((), jnp.int32),
            own_start=jnp.zeros((), jnp.int32),
            own_step=jnp.exp(-2 * log_step),
            anchor=-2 * log_step,
            settled=jnp.zeros((), jnp.bool_),
        )
        if chart is not None:  # PooledStreaming with a Centering
            empty = jnp.zeros_like(chart)
            fit = fit._replace(
                chart=chart,
                centering=chart,
                centering_lag=chart,
                location=empty,
                score_sq=empty,
                scale_sq=empty,
                log_scale=empty,
                log_scale_sq=empty,
            )
    else:
        point = _point(position, grad)
        tree = TreeEvidence(point, point, Indices(zero, zero, zero, zero))
        start = Evidence(point, jnp.int32(include_initial))
        fit = DiagonalState(
            tree=tree,
            active=start,
            background=start,
            switch_work=zero,
            update_work=zero,
            window=_empty_evidence(point),
            last_shape=jnp.full_like(position, jnp.nan),
        )
    counts = jnp.zeros(n_windows, jnp.int32)
    return Adaptation(
        step=step,
        metric=metric,
        dual=_start_dual(step),
        symmetric_sum=0 * step,
        fit=fit,
        phase=zero,
        failed=False,
        evaluations=counts,
        transitions=counts,
        divergences=counts,
    )


def _centering(schedule):
    """The Centering a schedule learns, or None: only PooledStreaming can have one."""
    return getattr(schedule, "centering", None)


def _initial_lanes(policy, schedule, lanes, chains):
    """Every lane's adaptation state under `policy` and `schedule` at the start of its
    chain: `_initial` at the lane's state, with the chain's step size, metric and, when
    the schedule learns a centering, chart."""
    start = lanes.proposal
    chart = None if _centering(schedule) is None else chains.chart
    initial = partial(
        _initial,
        n_windows=len(schedule.lengths()),
        include_initial=getattr(policy, "include_initial", False),
        policy=policy,
        streaming=isinstance(schedule, PooledStreaming),
    )
    return jax.vmap(
        lambda position, grad, step, metric, chart: initial(
            position, grad, step, metric, chart=chart
        )
    )(start.position, start.grad, chains.step_size, chains.inverse_mass, chart)


def _log_diagonal(var, estimator):
    position, score = jnp.split(var, 2)
    if estimator == "position":
        return jnp.log(position)
    return 0.5 * (jnp.log(position) - jnp.log(score))


def _inverse_mass(var, old, count, estimator="position_score", shrinkage=3.0):
    log_fit = _log_diagonal(var, estimator)
    log_old = jnp.log(old)
    weight = count / jnp.maximum(count + shrinkage, 1)
    value = jnp.exp(log_old + weight * (log_fit - log_old))
    return jnp.where(jnp.isfinite(value) & (value > 0), value, old)


def _track_tree(
    previous,
    sources,
    direction,
    leaf,
    chosen,
    delta,
    probabilities,
    take_leaf,
    take_tree,
    ended,
    divergent,
):
    """Share leaf arithmetic between the fitting estimate and its independent monitor."""
    observations = {}
    subtree, trajectory, indices = previous
    for source in sources:
        if source == "eligible_leaves":
            valid = (delta > -jnp.log(100.0)) & jnp.all(jnp.isfinite(leaf.mean))
            observations[source] = Evidence(leaf, valid.astype(jnp.int32))
        elif source == "nuts":
            p_leaf, p_tree = probabilities
            subtree = _mix(subtree, leaf, p_leaf)
            trajectory = _mix(trajectory, subtree, p_tree)
            observations[source] = Evidence(trajectory, ended.astype(jnp.int32))
        elif source == "eligible_selected":
            left, right, sub, selected = indices
            left -= (direction < 0).astype(jnp.int32)
            right += (direction > 0).astype(jnp.int32)
            sub = jnp.where(take_leaf, jnp.where(direction < 0, left, right), sub)
            selected = jnp.where(take_tree, sub, selected)
            valid = jnp.where(divergent, jnp.abs(selected) > 4, selected != 0)
            observations[source] = Evidence(chosen, (ended & valid).astype(jnp.int32))
            indices = _where(
                ended,
                jax.tree.map(jnp.zeros_like, indices),
                Indices(left, right, sub, selected),
            )
        else:
            observations[source] = Evidence(chosen, ended.astype(jnp.int32))
    tree = TreeEvidence(
        subtree,
        _where(ended, chosen, trajectory),
        indices,
    )
    return tree, observations


def _clock(clock, steps, transitions):
    return steps if clock == "gradients" else transitions


def _update_diagonal(
    policy,
    schedule,
    lane,
    rec,
    ended,
    leaf,
    prob,
    delta,
    take_leaf,
    take_tree,
    stats,
    metric,
    boundary,
    final,
):
    adaptive = isinstance(schedule, AdaptiveWindows)
    monitor = (schedule.evidence or policy.evidence) if adaptive else policy.evidence
    sources = tuple(dict.fromkeys((policy.evidence, monitor)))
    selected = _point(lane.proposal.position, lane.proposal.grad)
    tree, observations = _track_tree(
        stats.tree,
        sources,
        lane.direction,
        _point(leaf.position, leaf.grad),
        selected,
        delta,
        prob,
        take_leaf,
        take_tree,
        ended,
        rec.is_divergent,
    )
    observation = observations[policy.evidence]
    empty = _empty_evidence(selected)

    window, shape = stats.window, stats.last_shape
    stable = jnp.bool_(False)
    span = evidence = None
    if adaptive:
        # Fit the diagnostic separately on disjoint windows, even if the installed
        # diagonal keeps all its history or uses a different trajectory source.
        window = _observe(window, observations[monitor], policy.variance)
        candidate = _log_diagonal(window.moments.var, policy.estimator)
        change = 0.5 * (candidate - shape)
        span = jnp.max(change) - jnp.min(change)
        stable = jnp.all(jnp.isfinite(change)) & (span < jnp.log(schedule.tolerance))
        evidence = window
        shape = jnp.where(boundary & ~final, candidate, shape)
        window = _where(boundary, empty, window)

    active = _observe(stats.active, observation, policy.variance)
    background = stats.background
    switch_work = stats.switch_work + _clock(
        policy.switch_clock or schedule.clock, rec.num_integration_steps, 1
    )
    switch = (
        boundary
        if policy.switch_interval == "window"
        else ended & (switch_work >= policy.switch_interval)
    )
    if policy.memory == "overlapping":
        background = _observe(background, observation, policy.variance)
        active = _where(switch & (background.weight > 0), background, active)
        background = _where(switch, empty, background)

    update_work = stats.update_work + _clock(
        policy.update_clock, rec.num_integration_steps, 1
    )
    install = boundary
    if policy.update_interval != "window":
        install |= ended & (update_work >= policy.update_interval)
    if policy.estimator != "fixed":
        metric = jnp.where(
            install & ~final & (active.weight > 0),
            _inverse_mass(
                active.moments.var,
                metric,
                active.weight,
                policy.estimator,
                policy.shrinkage,
            ),
            metric,
        )
    if policy.memory == "window":
        active = _where(switch, empty, active)

    fit = DiagonalState(
        tree,
        _where(final, stats.active, active),
        _where(final, stats.background, background),
        jnp.where(ended & ~final, jnp.where(switch, 0, switch_work), stats.switch_work),
        jnp.where(ended & ~final, jnp.where(install, 0, update_work), stats.update_work),
        _where(final, stats.window, window),
        shape,
    )
    return fit, metric, stable, span, evidence


def _start_stream(stats, take):
    """Start the pooled estimates from the chains in `take` (batched stats).

    The initial metric and step size are the geometric means of the chains' own, and
    the pooled moments start, with zero weight, at the mean starting point. Each chain
    starts with its own step size.
    """
    fit = stats.fit
    n = jnp.sum(take)
    own = jnp.log(fit.own_step)
    anchor = jnp.nanmedian(jnp.where(take, own, jnp.nan))

    def mean(x):
        rows = take.reshape((-1,) + (1,) * (x.ndim - 1))
        return jnp.broadcast_to(jnp.sum(jnp.where(rows, x, 0), axis=0) / n, x.shape)

    prior, log_step = mean(fit.prior), mean(fit.log_step)
    center = mean(fit.moments.mean)
    fit = fit._replace(
        moments=Moments(center, jnp.zeros_like(center)),
        prior=prior,
        log_metric=prior,
        metric_lag=prior,
        log_step=log_step,
        step_lag=log_step,
        anchor=jnp.broadcast_to(anchor, own.shape),
    )
    if fit.chart is not None:
        chart = mean(fit.chart)
        fit = fit._replace(centering=chart, centering_lag=chart)
    return stats._replace(fit=fit)


def _implied_inverse_step(acceptance, step, target):
    """`1 / step**2` at which a trajectory's acceptance would have met the target.

    `1 - acceptance` is taken to grow with the square of the step size. The implied step
    size is at most `_STEP_GROWTH` times the trajectory's own.
    """
    rejected = jnp.maximum(1 - acceptance, (1 - target) / _STEP_GROWTH**2)
    return rejected / ((1 - target) * step**2)


def _forget(count, new):
    """Clock after `new` units, and the factor by which older weights are kept."""
    total = count + new
    keep = jnp.where(new > 0, (count / jnp.where(new > 0, total, 1)) ** _FORGETTING, 1)
    return total, keep


def _pool_stream(fit, totals, policy, tolerance):
    """Fold one round's batch totals into the pooled estimates and test how they changed.

    Returns the updated estimates; whether each has stayed within `tolerance` of its lagged
    value while its evidence at least doubled; the larger of the two changes; and the
    factors by which this round kept the older metric and step-size evidence.
    """
    weight, shifted, squares, reports, implied = totals
    count, keep = _forget(fit.count, weight)
    total = keep * fit.weight + weight
    some = weight > 0
    share = jnp.where(some, weight / jnp.where(some, total, 1), 0)
    shift = shifted / jnp.where(some, weight, 1)
    moments = _mix(
        fit.moments,
        Moments(
            fit.moments.mean + shift,
            jnp.maximum(squares / jnp.where(some, weight, 1) - shift**2, 0),
        ),
        share,
    )
    log_metric = fit.log_metric
    if policy.estimator != "fixed":
        fitted = _log_diagonal(moments.var, policy.estimator)
        trust = total / jnp.maximum(total + policy.shrinkage, 1)
        value = fit.prior + trust * (fitted - fit.prior)
        log_metric = jnp.where(some & jnp.isfinite(value), value, fit.log_metric)
    lag = jnp.where(some, fit.count / jnp.where(some, count, 1), 1)
    metric_lag = lag * fit.metric_lag + (1 - lag) * log_metric

    step_count, step_keep = _forget(fit.step_count, reports)
    step_weight = step_keep * fit.step_weight + reports
    ended = reports > 0
    inverse_step = jnp.where(
        ended,
        (step_keep * fit.step_weight * fit.inverse_step + implied)
        / jnp.where(ended, step_weight, 1),
        fit.inverse_step,
    )
    defined = (inverse_step > 0) & jnp.isfinite(inverse_step)
    log_step = jnp.where(defined, -0.5 * jnp.log(inverse_step), fit.log_step)
    lag = jnp.where(ended, fit.step_count / jnp.where(ended, step_count, 1), 1)
    step_lag = lag * fit.step_lag + (1 - lag) * log_step

    # Each estimate is compared with its lagged value. It has settled once that change
    # stayed below the tolerance while its evidence at least doubled: a first estimate,
    # or one that moved, restarts the count from the current clock and the lagged value
    # from the estimate itself. A lagged value that kept its history would hold the
    # estimates of a transient against the settled one for a multiple of its length.
    limit = jnp.log(tolerance)
    half = 0.5 * (log_metric - metric_lag)
    metric_change = jnp.max(half) - jnp.min(half)
    step_change = jnp.abs(log_step - step_lag)
    moved = ~(jnp.isfinite(metric_change) & (metric_change < limit)) | (fit.count == 0)
    metric_since = jnp.where(some & moved, count, fit.metric_since)
    metric_lag = jnp.where(some & moved, log_metric, metric_lag)
    moved = ~(defined & (step_change < limit)) | (fit.step_count == 0)
    step_since = jnp.where(ended & moved, step_count, fit.step_since)
    step_lag = jnp.where(ended & moved, log_step, step_lag)
    change = jnp.maximum(metric_change, step_change)
    held = (
        (metric_since > 0)
        & (step_since > 0)
        & (count >= 2 * metric_since)
        & (step_count >= 2 * step_since)
        & jnp.isfinite(change)
        & (change < limit)
    )
    fit = fit._replace(
        moments=moments,
        weight=total,
        count=count,
        log_metric=log_metric,
        metric_lag=metric_lag,
        inverse_step=inverse_step,
        step_weight=step_weight,
        step_count=step_count,
        log_step=log_step,
        step_lag=step_lag,
        metric_since=metric_since,
        step_since=step_since,
    )
    return fit, held, change, keep, step_keep


def _lane_median(values, take):
    """The median of the finite `values` over the lanes in `take`, by bisection with psums
    over lanes (the lower of the two middle values when their number is even).

    A value that is not finite takes no part: one infinite value would hold every
    bisection midpoint at infinity. A chain's own 1 / step**2 is infinite when its first
    step size was below about 1e-154 (in float32, 5e-20), as a step search leaves a chain
    that nothing helps; with it in the median, no chain would agree with the median and
    no chain's warmup would end.
    """
    take = take & jnp.isfinite(values)
    limits = jnp.finfo(values.dtype)
    low = jax.lax.pmin(jnp.where(take, values, limits.max), "lanes")
    high = jax.lax.pmax(jnp.where(take, values, limits.min), "lanes")
    half = 0.5 * jax.lax.psum(take.astype(values.dtype), "lanes")
    for _ in range(_BISECTIONS):
        middle = 0.5 * (low + high)
        below = jax.lax.psum((take & (values <= middle)).astype(values.dtype), "lanes")
        low, high = (
            jnp.where(below >= half, low, middle),
            jnp.where(below >= half, middle, high),
        )
    return high


def _drop_step_evidence(fit, restart):
    """Drop all pooled step-size evidence and its clock (`restart`, the same in every
    pooling lane); the estimate stays until new evidence arrives.

    A chain that leaves the chains' band keeps what it contributed while inside it, as
    its metric evidence stays: until 0.1.26 it took its step-size evidence with it while
    the step-size clock kept counting that evidence, so a pool whose chains leave the
    band now and then held a small part of what its clock asked to double.
    """
    return fit._replace(
        step_weight=jnp.where(restart, 0, fit.step_weight),
        step_count=jnp.where(restart, 0, fit.step_count),
        own_reports=jnp.where(restart, 0, fit.own_reports),
        own_steps=jnp.where(restart, 0, fit.own_steps),
    )


def _update_stream(fit, observation, weight, reports, implied, policy, tolerance):
    """Update pooled and per-chain estimates from one round's evidence in each lane."""
    # Excluded evidence must be an exact zero, including when its moments are nonfinite.
    shift = jnp.where(weight > 0, observation.mean - fit.moments.mean, 0)
    variance = jnp.where(weight > 0, observation.var, 0)
    implied = jnp.where(reports, implied, 0)
    totals = jax.lax.psum(
        (weight, weight * shift, weight * (variance + shift**2), reports, implied),
        "lanes",
    )
    fit, held, change, keep, step_keep = _pool_stream(fit, totals, policy, tolerance)
    own_weight = keep * fit.own_weight + weight
    share = weight / jnp.where(own_weight > 0, own_weight, 1)
    fit = fit._replace(
        own_weight=own_weight,
        own_moments=_mix(fit.own_moments, observation, share),
        own_reports=step_keep * fit.own_reports + reports,
        own_steps=step_keep * fit.own_steps + implied,
    )
    return fit, held, change, step_keep


def _own_sums(fit):
    """Squared cluster influences for log variances and inverse step (psum them).

    Each chain's variance contribution is centered at the *current pooled* mean.
    Subtract paired position/score influences before squaring to retain covariance.
    """
    w, r = fit.own_weight, fit.own_reports
    own = fit.own_moments
    spread = own.var + (own.mean - fit.moments.mean) ** 2
    relative = jnp.where(
        w > 0,
        w * (spread - fit.moments.var) / (fit.weight * fit.moments.var),
        0,
    )
    position, score = jnp.split(relative, 2)
    step = jnp.where(
        r > 0,
        (fit.own_steps - r * fit.inverse_step) / (fit.step_weight * fit.inverse_step),
        0,
    )
    one = jnp.ones((), w.dtype)
    return (
        (position**2, (position - score) ** 2, jnp.where(w > 0, one, 0)),
        (step**2, jnp.where(r > 0, one, 0)),
    )


def _cluster_error(squares, clusters):
    """Cluster standard error, undefined until two chains have contributed."""
    return jnp.where(
        clusters > 1,
        jnp.sqrt(clusters / jnp.maximum(clusters - 1, 1) * squares),
        jnp.nan,
    )


def _standard_error(sums, policy):
    """The larger of the largest standard error of a pooled coordinate's log scale and
    that of the log step size (nan until two chains have contributed)."""
    metric, step = sums
    error = 0.5 * _cluster_error(*step)
    if policy.estimator != "fixed":
        position, paired, clusters = metric
        if policy.estimator == "position":
            scale = 0.5 * _cluster_error(position, clusters)
        else:
            scale = 0.25 * _cluster_error(paired, clusters)
        error = jnp.maximum(error, jnp.max(scale))
    return error


def _effect_prior(centering, position):
    """Each effect's prior location and log scale, with the shape of its groups."""
    shape = centering.groups.shape
    return tuple(jnp.broadcast_to(x, shape) for x in centering.prior(position))


def _centering_target(precision, mean_log_scale, sd_log_scale, z_low):
    """The share of each effect's spread its data explain, `lambda s**2 / (1 + lambda
    s**2)`, at the low prior scale `s = exp(mean_log_scale - z_low * sd_log_scale)`.

    `precision` is the data's precision `lambda` on the effect in model coordinates. This
    is the moment initializer's rule: its relative variance `v exp(-2 c l)` of the
    effect in chart `c` is `1 / (1 + lambda exp(2 l))`.
    """
    low = jnp.exp(2 * (mean_log_scale - z_low * sd_log_scale))
    return precision * low / (1 + precision * low)


def _first_lane(tree):
    """Lane 0's values in every lane, exactly (a psum over lanes of lane 0's alone).

    Every lane computes the pooled estimates from the same sums, but on a CPU its
    rounding can differ in the last bit (vectorized and scalar code paths), so what the
    lanes install and decide is taken from lane 0.
    """
    first = jax.lax.axis_index("lanes") == 0

    def take(x):
        x = jnp.asarray(x)
        if x.dtype == jnp.bool_:
            return jax.lax.psum(jnp.where(first, x, False).astype(jnp.int32), "lanes") > 0
        return jax.lax.psum(jnp.where(first, x, 0), "lanes")

    return jax.tree.map(take, tree)


def _pool_centering(centering, fit, old, proposal, chart, reports, keep, tolerance):
    """Fold this round's trajectory ends into the pooled centering (psums over lanes).

    By the Fisher identity, the mean square of the noncentered effect's score is `1 +
    lambda E[s**2]`, with `lambda` the data's precision on the effect, whatever the chart
    the chains run in. When the pooled chart moves, the pooled moments and metric of the
    effect coordinates move with it, scaled at the mean prior location and log scale.
    Returns the estimates, whether the chart stayed within the tolerance while the step
    clock at least doubled, and its change.
    """
    groups = centering.groups
    location, log_scale = _effect_prior(centering, proposal.position)
    score = proposal.grad[groups] * jnp.exp(chart * log_scale)
    values = (location, score**2, jnp.exp(2 * log_scale), log_scale, log_scale**2)
    sums = jax.lax.psum(tuple(jnp.where(reports, v, 0) for v in values), "lanes")
    some = fit.step_count > old.step_count  # a trajectory ended in this round
    weight = jnp.where(some, fit.step_weight, 1)
    previous = (old.location, old.score_sq, old.scale_sq, old.log_scale, old.log_scale_sq)
    location, score_sq, scale_sq, mean_log, log_sq = (
        jnp.where(some, (keep * old.step_weight * x + new) / weight, x)
        for x, new in zip(previous, sums, strict=True)
    )
    precision = jnp.maximum(score_sq - 1, 0) / jnp.where(scale_sq > 0, scale_sq, 1)
    spread = jnp.sqrt(jnp.maximum(log_sq - mean_log**2, 0))
    target = _centering_target(precision, mean_log, spread, centering.z_low)
    target = jnp.where(some & (scale_sq > 0) & jnp.isfinite(target), target, old.centering)
    lag = jnp.where(some, old.step_count / jnp.where(some, fit.step_count, 1), 1)
    centering_lag = lag * old.centering_lag + (1 - lag) * target
    change = jnp.max(jnp.abs(target - centering_lag))
    target, centering_lag, change = _first_lane((target, centering_lag, change))
    limit = jnp.log(tolerance)
    moved = some & ((change >= limit) | (old.step_count == 0))
    step_since = jnp.where(moved, fit.step_count, fit.step_since)
    centering_lag = jnp.where(moved, target, centering_lag)

    # In chart c an effect coordinate is c mu + z s**c: moving to c' scales its spread by
    # s**(c' - c) and its score by the inverse.
    index, dim = groups.ravel(), proposal.position.size
    factor = ((target - old.centering) * mean_log).ravel()  # log of s**(c' - c)
    both = jnp.concatenate((index, index + dim))
    rescale = jnp.exp(2 * jnp.concatenate((factor, -factor)))
    m, c = location.ravel(), old.centering.ravel()

    def move_moments(moments):
        mean = moments.mean
        mean = mean.at[index].set(
            target.ravel() * m + (mean[index] - c * m) * jnp.exp(factor)
        )
        mean = mean.at[index + dim].multiply(jnp.exp(-factor))
        return Moments(mean, moments.var.at[both].multiply(rescale))

    fit = fit._replace(
        moments=move_moments(fit.moments),
        prior=fit.prior.at[index].add(2 * factor),
        log_metric=fit.log_metric.at[index].add(2 * factor),
        metric_lag=fit.metric_lag.at[index].add(2 * factor),
        own_moments=move_moments(fit.own_moments),
        centering=target,
        centering_lag=centering_lag,
        location=location,
        score_sq=score_sq,
        scale_sq=scale_sq,
        log_scale=mean_log,
        log_scale_sq=log_sq,
        step_since=step_since,
    )
    held = (change < limit) & (fit.step_count >= 2 * step_since)
    return fit, held, change


def _rechart_position(centering, position, old, new):
    """The coordinates in chart `new` of the model point that `position` is in `old`."""
    groups = centering.groups
    location, log_scale = _effect_prior(centering, position)
    z = (position[groups] - old * location) * jnp.exp(-old * log_scale)
    return position.at[groups].set(new * location + z * jnp.exp(new * log_scale))


def _rechart(centering, proposal, old, new):
    """The same model point in chart `new`, with its log density and gradient from those
    in chart `old`: no evaluation of the density.

    The map back to `old` changes only the effect coordinates, scaling each by
    `exp((old - new) log_scale)` given the others, so its log Jacobian is the sum of those
    exponents.
    """
    groups = centering.groups
    position = _rechart_position(centering, proposal.position, old, new)

    def back(x):
        m, s = _effect_prior(centering, x)
        return x.at[groups].set(old * m + (x[groups] - new * m) * jnp.exp((old - new) * s))

    def log_jacobian(x):
        return jnp.sum((old - new) * _effect_prior(centering, x)[1])

    _, pullback = jax.vjp(back, position)
    grad = pullback(proposal.grad)[0] + jax.grad(log_jacobian)(position)
    return proposal._replace(
        position=position,
        logdensity=proposal.logdensity + log_jacobian(position),
        grad=grad,
    )


def _progress(completed, warming):
    """A lane's count of completed warmup transitions, standardized across the warming
    lanes (mean and standard deviation through psums over lanes) and clipped to [-2, 2];
    zero when every warming lane has completed the same number."""
    weight = warming.astype(completed.dtype)
    count, total = jax.lax.psum((weight, weight * completed), "lanes")
    deviation = completed - total / jnp.maximum(count, 1)
    spread = jax.lax.psum(weight * deviation**2, "lanes") / jnp.maximum(count, 1)
    positive = spread > 0
    z = deviation / jnp.sqrt(jnp.where(positive, spread, 1))
    return jnp.where(positive, jnp.clip(z, -2, 2), 0)


def _own_clocks(fit, old, done, ended, restart):
    """Note this chain's completed warmup transitions when an estimate moves, and say
    whether it has yet to at least double them (and complete two) on that estimate's
    own clock. Inside the vmap over lanes; the moves are lane 0's (see _first_lane).

    `old` is the fit before this round, `done` the chain's completed transitions before
    it, and `restart` whether this round dropped all step-size evidence
    (_drop_step_evidence). The metric's evidence clock runs from the start of warmup, so
    its count is the chain's total. The step size's clock starts again with its evidence,
    so its count runs from the chain's total then, `own_start`: transitions whose
    evidence was dropped are not asked to double again. With a Centering the chart is on
    the step-size clock.
    """
    metric_moved, step_moved = _first_lane(
        (fit.metric_since != old.metric_since, fit.step_since != old.step_since)
    )
    completed = done + ended
    start = jnp.where(restart, done, fit.own_start)
    metric_since = jnp.where(metric_moved, completed, fit.own_metric_since)
    step_since = jnp.where(step_moved, completed, fit.own_step_since)
    short = (completed < 2 * jnp.maximum(metric_since, 1)) | (
        completed - start < 2 * jnp.maximum(step_since - start, 1)
    )
    fit = fit._replace(
        own_metric_since=metric_since, own_step_since=step_since, own_start=start
    )
    return fit, short


def _tuned(chain, stats, centering=None):
    """The chain with the step size, metric and (with a Centering) chart in `stats`."""
    chain = chain._replace(step_size=stats.step, inverse_mass=stats.metric)
    return chain if centering is None else chain._replace(chart=stats.fit.chart)


def _unjittered_while_warming(chain, sampling):
    """The chain for this leapfrog step: a sampling step jitter applies only to the
    transitions of chains that have finished warmup (`sampling`)."""
    if chain.step_jitter is None:
        return chain
    return chain._replace(step_jitter=jnp.where(sampling, chain.step_jitter, 0))


def _acceptance(acceptance, stats, rec, delta, final=True):
    """The acceptance statistic of the lane's trajectory so far, and the running sum of
    the symmetric one: "mean" is the tree's, "symmetric" the mean over its leaves of
    `2 / (1 + exp(|energy error|))`, and "late_symmetric" the latter in the `final`
    window only."""
    alpha = rec.acceptance_rate
    symmetric_sum = stats.symmetric_sum
    if acceptance != "mean":
        symmetric_sum += 2 * jax.nn.sigmoid(-jnp.abs(delta))
        symmetric = symmetric_sum / rec.num_integration_steps
        late = acceptance == "late_symmetric"
        alpha = jnp.where(final, symmetric, alpha) if late else symmetric
    return alpha, symmetric_sum


def _counted(stats, window, steps, ended, divergent):
    """The counts of `window` after a leapfrog: `steps` more gradients, and a transition
    (a divergent one) when the trajectory `ended`."""
    return dict(
        evaluations=stats.evaluations.at[window].add(steps),
        transitions=stats.transitions.at[window].add(ended.astype(jnp.int32)),
        divergences=stats.divergences.at[window].add((ended & divergent).astype(jnp.int32)),
    )


def _finish_step(
    chain,
    lane,
    stats,
    next_stats,
    rec,
    ended,
    *,
    finishing,
    restart,
    doubling,
    stream,
    centering=None,
    failed=None,
    warming=None,
    sampling_key=None,
    event=None,
    save_history=False,
):
    """End one warmup leapfrog of a lane, whichever schedule adapts its chain.

    The lane begins its next transition (`restart`) or subtree (`doubling`) with the
    tuning in `next_stats`. `finishing` marks a chain whose warmup ends in this round,
    `failed` one that ran out of adaptive windows (None for a schedule that cannot).

    In `warmup` (`stream` false) both leave their lane, which then waits for a chain.
    In a stream every lane keeps its chain: a finishing one starts sampling transition
    zero from its current state with `sampling_key`, the independent key that
    `warmup().jobs` carries; a failed one leaves its lane; and a lane that was already
    sampling (not `warming`) keeps its tuning and reports the transition it completed.
    `event(next_stats)` gives the diagnostics of this round for an `on_warmup` callback.
    With `save_history`, the last value says whether a warmup transition completed.
    """
    if not stream:
        lane = _begin_next(_tuned(chain, next_stats, centering), lane, restart, doubling)
        active = lane.active & ~finishing
        active = active if failed is None else active & ~failed
        return lane._replace(active=active), next_stats
    keep = lane.active & ~warming & ended
    next_stats = _where(warming, next_stats, stats)
    updated = _tuned(chain, next_stats, centering)._replace(
        key=jnp.where(finishing, sampling_key, chain.key)
    )
    lane = lane._replace(draw=jnp.where(finishing, 0, lane.draw))
    if failed is not None:
        lane = lane._replace(active=lane.active & ~failed)
    lane = _begin_next(updated, lane, restart, doubling)
    result = updated, lane, next_stats, rec, keep
    if event is not None:
        result = (*result, event(next_stats))
    return (*result, warming & ended) if save_history else result


def _stream_step(
    logdensity,
    max_depth,
    policy,
    schedule,
    acceptance,
    target,
    chain,
    lane,
    stats,
    *,
    stream,
    sampling_key,
    observe,
    save_history,
):
    """One chain's leapfrog under PooledStreaming, inside the batch's vmap over lanes.

    The trajectories that end in this round enter the pooled estimates through a psum
    over lanes, so every lane computes the same estimates and the same decision on
    whether they have settled. A warming chain installs the estimates when its trajectory
    ends. Once they have settled, a chain freezes in the first round in which it is pooled
    or its own step size allows the shared one: it installs the final estimates and starts
    its first sampling transition from its current state, abandoning a warmup trajectory
    still in progress. Chains can freeze in different rounds. With a Centering, each
    chain runs in its own chart and moves to the pooled one when it installs.
    """
    centering = schedule.centering
    chain = _tuned(chain, stats, centering)
    sampling = stats.phase > 0
    lane, rec, ended, sub_done, leaf, prob, delta, take_leaf, take_tree = _advance(
        logdensity,
        max_depth,
        _unjittered_while_warming(chain, sampling),
        lane,
        warmup_info=True,
        sampling=sampling,
    )
    fit = stats.fit
    dtype = fit.weight.dtype
    warming = lane.active & (stats.phase == 0)
    tree, observations = _track_tree(
        fit.tree,
        (policy.evidence,),
        lane.direction,
        _point(leaf.position, leaf.grad),
        _point(lane.proposal.position, lane.proposal.grad),
        delta,
        prob,
        take_leaf,
        take_tree,
        ended,
        rec.is_divergent,
    )
    observation = observations[policy.evidence]

    alpha, symmetric_sum = _acceptance(acceptance, stats, rec, delta)

    reports = warming & ended
    implied = _implied_inverse_step(alpha, chain.step_size, target)
    # Each warming chain runs its own step size, which follows what its own trajectories
    # imply by a constant factor a trajectory. The pooled estimates take the evidence of
    # the chains whose own step size is within _STEP_GROWTH of the chains' median: a
    # chain elsewhere (one still in a place that needs much smaller steps) would set
    # every chain's step size, since a trajectory rejected outright asks for less than
    # half its own, whatever that is. A chain outside that range adds nothing until it
    # is back, and keeps what it gave while inside: one trajectory can take a chain's own
    # step size out of the range (at a target of 0.95, one rejected outright divides it
    # by 3.9). Step-size evidence from before that median moved by the factor is
    # dropped: it says nothing about step sizes that far from its own.
    settled = fit.settled
    pooling = warming & ~settled
    usable = reports & jnp.isfinite(implied) & (implied > 0)
    own_step = jnp.where(
        usable, (1 - _OWN_GAIN) * fit.own_step + _OWN_GAIN * implied, fit.own_step
    )
    log_own = jnp.log(own_step)
    reach = 2 * jnp.log(jnp.asarray(_STEP_GROWTH, dtype))
    middle = _first_lane(_lane_median(log_own, pooling))
    agree = jnp.abs(log_own - middle) <= reach
    restart = pooling & (jnp.abs(middle - fit.anchor) > reach)
    before = _drop_step_evidence(
        fit._replace(
            tree=tree, own_step=own_step, anchor=jnp.where(restart, middle, fit.anchor)
        ),
        restart,
    )
    pooled = pooling & agree
    weight = jnp.where(pooled, observation.weight, 0).astype(dtype)
    fit, held, change, step_keep = _update_stream(
        before,
        observation.moments,
        weight,
        (reports & pooled).astype(dtype),
        implied,
        policy,
        schedule.tolerance,
    )
    if centering is not None:
        fit, chart_held, chart_change = _pool_centering(
            centering,
            fit,
            before,
            lane.proposal,
            chain.chart,
            reports & pooled,
            step_keep,
            schedule.tolerance,
        )
        held = held & chart_held
        change = jnp.maximum(change, chart_change)
    error = _standard_error(jax.lax.psum(_own_sums(fit), "lanes"), policy)
    # Settled: no change beyond the tolerance while the evidence doubled, and estimates
    # whose two standard errors are within it.
    statistic = jnp.maximum(change, 2 * error)
    stable = held & jnp.isfinite(statistic) & (statistic < jnp.log(schedule.tolerance))
    # The evidence must also have doubled in every chain, not only in the pool: with many
    # chains the pooled evidence doubles in each early round because more chains report,
    # mostly from the short trajectories that end first, and the estimates can look
    # settled before some chains have completed a single transition. So each chain
    # notes its completed transitions whenever an estimate moves, and warmup waits until
    # every pooled chain has at least doubled that count (see _own_clocks).
    fit, short = _own_clocks(fit, stats.fit, stats.transitions[0], ended, restart)
    behind = pooled & short
    stable &= jax.lax.psum(behind.astype(jnp.int32), "lanes") == 0
    # Once the estimates have settled they stay. The pooled chains take them in that
    # round, and so does a chain whose own step size is larger: a step size smaller than
    # its own is safe. A chain whose own step size is smaller than the shared one by more
    # than _STEP_GROWTH keeps warming with its own, and takes them once it no longer is.
    fit = _where(settled, stats.fit._replace(tree=fit.tree, own_step=fit.own_step), fit)
    # The same installed estimates and the same decision in every lane (see _first_lane).
    stable, step, metric = _first_lane(
        (stable, jnp.exp(fit.log_step), jnp.exp(fit.log_metric))
    )
    joins = log_own + 2 * jnp.log(step) <= reach
    freeze = warming & (stable | settled) & (pooled | joins)
    fit = fit._replace(settled=settled | (pooling & stable))
    jittered = own_step**-0.5  # the chain's next warmup trajectory's step size
    if schedule.synchronize > 0:
        completed = (stats.transitions[0] + ended).astype(dtype)
        jittered = jittered * jnp.exp(-schedule.synchronize * _progress(completed, warming))
    if schedule.jitter > 0:
        key = jax.random.fold_in(
            jax.random.fold_in(chain.key, lane.draw), _WARMUP_JITTER_TAG
        )
        noise = jax.random.normal(key, (), dtype)
        jittered = jittered * jnp.exp(schedule.jitter * noise)
    if centering is not None:
        install = warming & (ended | freeze)
        recharted = _rechart(centering, lane.proposal, chain.chart, fit.centering)
        lane = lane._replace(proposal=_where(install, recharted, lane.proposal))
        fit = fit._replace(chart=jnp.where(install, fit.centering, fit.chart))
    # A freeze abandons the trajectory in progress: its gradients count, it does not.
    spent = jnp.where(ended | freeze, rec.num_integration_steps, 0)
    next_stats = stats._replace(
        step=jnp.where(freeze, step, jnp.where(ended, jittered, stats.step)),
        metric=jnp.where(freeze | ended, metric, stats.metric),
        symmetric_sum=jnp.where(ended, 0, symmetric_sum),
        fit=fit,
        phase=jnp.where(freeze, 1, stats.phase),
        **_counted(stats, 0, spent, ended, rec.is_divergent),
    )

    def event(next_stats):
        return _StepEvents(
            closed=freeze,
            divergent=reports & rec.is_divergent,
            phase=stats.phase,
            evaluations=next_stats.evaluations[0],
            transitions=next_stats.transitions[0],
            divergences=next_stats.divergences[0],
            stable=stable,
            span=statistic,
            evidence=None,
        )

    return _finish_step(
        chain,
        lane,
        stats,
        next_stats,
        rec,
        ended,
        finishing=freeze,
        restart=ended | freeze,
        doubling=sub_done | freeze,
        stream=stream,
        centering=centering,
        warming=warming,
        sampling_key=sampling_key,
        event=event if observe else None,
        save_history=save_history,
    )


def _warm_step(
    logdensity,
    max_depth,
    policy,
    schedule,
    acceptance,
    restart_dual,
    budgets,
    target,
    chain,
    lane,
    stats,
    *,
    stream=False,
    sampling_key=None,
    observe=False,
    window_evidence=False,
    save_history=False,
):
    if isinstance(schedule, PooledStreaming):
        return _stream_step(
            logdensity,
            max_depth,
            policy,
            schedule,
            acceptance,
            target,
            chain,
            lane,
            stats,
            stream=stream,
            sampling_key=sampling_key,
            observe=observe,
            save_history=save_history,
        )
    chain = _tuned(chain, stats)
    sampling = stats.phase >= budgets.size
    lane, rec, ended, sub_done, leaf, prob, delta, take_leaf, take_tree = _advance(
        logdensity,
        max_depth,
        _unjittered_while_warming(chain, sampling),
        lane,
        warmup_info=True,
        sampling=sampling,
    )
    phase = stats.phase
    last = budgets.size - 1
    final = phase == last
    evaluations = stats.evaluations[phase] + rec.num_integration_steps
    transitions = stats.transitions[phase] + 1
    cost = _clock(schedule.clock, evaluations, transitions)
    final_cost = _clock(schedule.final_clock or schedule.clock, evaluations, transitions)
    boundary = ended & (jnp.where(final, final_cost, cost) >= budgets[phase])
    adaptive = isinstance(schedule, AdaptiveWindows)
    span = evidence = None
    if isinstance(policy, StructuredAdaptation):
        fit, metric, stable = _update_window(
            stats.fit,
            stats.metric,
            policy,
            lane,
            ended,
            boundary=boundary,
            fitting=lane.active & (phase < last),
            tolerance=schedule.tolerance if adaptive else 2.0,
            key=chain.key,
        )
        stable &= phase > 0
    else:
        fit, metric, stable, span, evidence = _update_diagonal(
            policy,
            schedule,
            lane,
            rec,
            ended,
            leaf,
            prob,
            delta,
            take_leaf,
            take_tree,
            stats.fit,
            stats.metric,
            boundary,
            final,
        )

    alpha, symmetric_sum = _acceptance(acceptance, stats, rec, delta, final)
    dual, step = _dual(stats.dual, alpha, target)
    reset = boundary & ~final & restart_dual
    smoothed = jnp.exp(dual.log_average)
    step = jnp.where(reset | (boundary & final), smoothed, step)
    dual = _where(reset, _start_dual(smoothed), dual)
    failed = boundary & (phase == last - 1) & ~stable if adaptive else jnp.bool_(False)
    new_phase = jnp.where(boundary & ~final & stable, last, phase + boundary)
    next_stats = Adaptation(
        step=jnp.where(ended, step, stats.step),
        metric=metric,
        dual=_where(ended, dual, stats.dual),
        symmetric_sum=jnp.where(ended, 0, symmetric_sum),
        fit=fit,
        phase=new_phase,
        failed=failed,
        **_counted(
            stats,
            phase,
            jnp.where(ended, rec.num_integration_steps, 0),
            ended,
            rec.is_divergent,
        ),
    )
    if stream:
        warming = lane.active & (stats.phase < budgets.size)
        # Not `boundary & final` alone: a lane whose chain failed runs on, without a
        # chain, in the final window that the failure moved it to.
        finishing = warming & boundary & final
    else:
        warming, finishing = None, boundary & final

    def event(next_stats):
        return _StepEvents(
            closed=warming & boundary,
            divergent=warming & ended & rec.is_divergent,
            phase=phase,
            evaluations=evaluations,
            transitions=transitions,
            divergences=next_stats.divergences[phase],
            stable=stable,
            span=span,
            evidence=evidence if window_evidence else None,
        )

    # A window boundary ends a transition, so the lane begins whatever just ended.
    return _finish_step(
        chain,
        lane,
        stats,
        next_stats,
        rec,
        ended,
        finishing=finishing,
        restart=ended,
        doubling=sub_done,
        stream=stream,
        failed=failed,
        warming=warming,
        sampling_key=sampling_key,
        event=event if observe else None,
        save_history=save_history,
    )


@lru_cache(maxsize=16)
def _compiled_warmup(logdensity, max_depth, policy, schedule, acceptance, restart_dual):
    def refill(lanes, chains, stats, take, job, rows, data, shared_data):
        keys = jax.vmap(jax.random.split)(jax.random.wrap_key_data(rows.key))
        rows = rows._replace(key=jax.random.key_data(keys[:, 0]))
        target = _bind_shared_data(logdensity, shared_data)
        previous = lanes.check
        lanes, chains = _assign(target, lanes, chains, take, job, rows, data)
        if previous is not None:
            # With jobs waiting, the loop returns as soon as a lane becomes idle.
            # Its next job starts on the same batched round clock.
            lanes = lanes._replace(check=lanes.check._replace(round=previous.round))
        if isinstance(policy, DiagonalAdaptation) and policy.initial == "gradient":
            grad = jnp.abs(lanes.proposal.grad)
            limits = jnp.finfo(grad.dtype)
            low, high = max(1e-20, limits.tiny), min(1e20, limits.max)
            metric = jnp.where(grad > 0, jnp.clip(1 / grad, low, high), chains.inverse_mass)
            chains = chains._replace(
                inverse_mass=jnp.where(take[:, None], metric, chains.inverse_mass)
            )
            # The momenta were drawn for the provided metric: begin again with this one.
            lanes = jax.vmap(_where)(take, jax.vmap(_begin)(chains, lanes), lanes)
        initial = _initial_lanes(policy, schedule, lanes, chains)
        if isinstance(schedule, PooledStreaming):
            initial = _start_stream(initial, take)
        valid = jnp.isfinite(lanes.proposal.logdensity) & jnp.all(
            jnp.isfinite(lanes.proposal.grad), axis=1
        )
        return (
            lanes,
            chains,
            jax.vmap(_where)(take, initial, stats),
            jax.random.key_data(keys[:, 1]),
            valid,
        )

    def run(lanes, stats, chains, shared_data, budgets, target, waiting):
        active_at_start = lanes.active
        advance = jax.vmap(
            partial(
                _warm_step,
                _bind_shared_data(logdensity, shared_data),
                max_depth,
                policy,
                schedule,
                acceptance,
                restart_dual,
                budgets,
                target,
            ),
            axis_name="lanes",
        )

        def iteration(state):
            next_state = advance(chains, *state)
            lanes, stats = jax.vmap(_where)(state[0].active, next_state, state)
            return lanes, stats

        def busy(state):
            active = state[0].active
            running = jnp.any(active) & (~waiting | jnp.all(active == active_at_start))
            if state[0].check is not None:
                running &= ~jnp.any(state[0].check.code > 0)
            return running

        return jax.lax.while_loop(busy, iteration, (lanes, stats))

    # Only the replaced lanes own independent buffers. Chains and stats can alias.
    return jax.jit(refill, donate_argnums=(0,)), jax.jit(run)


def _prepare_warmup(
    logdensity,
    jobs,
    window_evaluations,
    diagonal,
    schedule,
    acceptance,
    restart_dual,
    target_acceptance,
    data,
    num_lanes,
    max_depth,
    structured=None,
):
    if structured is not None and not isinstance(structured, StructuredAdaptation):
        raise TypeError("structured must be a StructuredAdaptation.")
    if diagonal is not None and (
        structured is not None or isinstance(jobs.inverse_mass, MetricFactor)
    ):
        raise ValueError(
            "Choose structured adaptation or a diagonal policy with diagonal jobs."
        )
    if diagonal is not None and not isinstance(diagonal, DiagonalAdaptation):
        raise TypeError("diagonal must be a DiagonalAdaptation.")
    if structured is None and isinstance(jobs.inverse_mass, MetricFactor):
        structured = StructuredAdaptation()
    if structured is None and diagonal is None:
        diagonal = DiagonalAdaptation()
    if schedule is not None and window_evaluations is not None:
        raise ValueError("Specify either schedule or window_evaluations.")
    if schedule is None:
        if window_evaluations is None:
            schedule = FixedWindows()
        else:
            lengths = tuple(map(index, window_evaluations))
            if len(lengths) < 2:
                raise ValueError("Supply at least two positive window budgets.")
            schedule = FixedWindows(lengths[:-1], lengths[-1])
    streaming = isinstance(schedule, PooledStreaming)
    if not isinstance(schedule, (FixedWindows, AdaptiveWindows, PooledStreaming)):
        raise TypeError(
            "schedule must be FixedWindows, AdaptiveWindows or PooledStreaming."
        )
    if isinstance(schedule, AdaptiveWindows) and diagonal and diagonal.estimator == "fixed":
        raise ValueError("A metric-stability endpoint requires a learned diagonal.")
    _choice("acceptance", acceptance, ("mean", "symmetric", "late_symmetric"))
    if (
        structured is not None
        and isinstance(schedule, AdaptiveWindows)
        and schedule.evidence not in (None, "selected")
    ):
        raise ValueError("Structured adaptation monitors its window of selected draws.")
    budgets = schedule.lengths()
    max_depth = _check_max_depth(max_depth)
    longest = 2**max_depth - 1
    clocks = (
        ()
        if streaming
        else (schedule.clock,) * (len(budgets) - 1)
        + (schedule.final_clock or schedule.clock,)
    )
    max_evaluations = 0
    max_transitions = 0
    for budget, clock in zip(() if streaming else budgets, clocks, strict=True):
        upper = budget + longest - 1 if clock == "gradients" else budget * longest
        max_evaluations += upper
        max_transitions += budget
        if upper > np.iinfo(np.int32).max:
            raise ValueError("Window budgets exceed the supported int32 count range.")
    # The PRNG draw index and cumulative evidence counters also live on the device.
    if max_transitions >= np.iinfo(np.int32).max or (
        diagonal is not None
        and diagonal.evidence == "eligible_leaves"
        and diagonal.memory != "window"
        and max_evaluations >= np.iinfo(np.int32).max
    ):
        raise ValueError("The total warmup budgets exceed the int32 count range.")
    if not isinstance(restart_dual, (bool, np.bool_)):
        raise TypeError("restart_dual must be a boolean.")
    if not 0 < target_acceptance < 1:
        raise ValueError("target_acceptance must lie strictly between 0 and 1.")
    logdensity, queue = _prepare_queue(logdensity, jobs, data)
    n_jobs, dim = queue.position.shape
    width = n_jobs if num_lanes is None else min(index(num_lanes), n_jobs)
    if width < 1 or dim < 1:
        raise ValueError("Warmup requires a chain, a coordinate and a lane.")
    if streaming:
        _check_streaming(
            diagonal, structured, queue, width, n_jobs, acceptance, restart_dual
        )
        if schedule.centering is not None:
            _check_centering(schedule.centering, queue)
    # _prepare_queue has checked jobs.step_size, as it does for every sampler.
    if not isinstance(queue.inverse_mass, MetricFactor):
        shape, arr = (n_jobs, dim), queue.inverse_mass
        if arr.shape != shape or not np.all(np.isfinite(arr) & (arr > 0)):
            raise ValueError(
                f"jobs.inverse_mass must have shape {shape} and finite positive entries."
            )
    if not np.all(np.isfinite(queue.position)):
        raise ValueError("Starting positions must be finite.")
    if structured is not None:
        queue = queue._replace(
            inverse_mass=_prepare_factor(queue.inverse_mass, structured.max_reflections)
        )
    return logdensity, queue, width, budgets, structured or diagonal, schedule, max_depth


def _check_centering(centering, queue):
    """A Centering needs every job's starting chart, effects inside the position and a
    prior that does not read them."""
    groups = centering.groups
    n_jobs, dim = queue.position.shape
    shape = (n_jobs, *groups.shape)
    if queue.chart is None or queue.chart.shape != shape:
        raise ValueError(f"A Centering needs jobs.chart of shape {shape}.")
    if np.any((queue.chart < 0) | (queue.chart > 1)):
        raise ValueError("Charts must lie in [0, 1].")
    if groups.max() >= dim:
        raise ValueError("groups names coordinates beyond the position.")
    tangent = np.zeros(dim, queue.position.dtype)
    tangent[groups.ravel()] = 1
    _, read = jax.jvp(
        partial(_effect_prior, centering),
        (jnp.asarray(queue.position[0]),),
        (jnp.asarray(tangent),),
    )
    if any(np.any(np.asarray(x) != 0) for x in read):
        raise ValueError("prior must not read the effect coordinates in groups.")


def _check_streaming(diagonal, structured, queue, width, n_jobs, acceptance, restart_dual):
    """PooledStreaming fits one diagonal for every chain from one shared dataset."""
    if n_jobs < 2:
        raise ValueError(
            "PooledStreaming requires at least two chains for standard errors."
        )
    if structured is not None or isinstance(queue.inverse_mass, MetricFactor):
        raise ValueError("PooledStreaming fits a diagonal metric; omit structured factors.")
    default = DiagonalAdaptation()
    ignored = [
        field.name
        for field in fields(DiagonalAdaptation)
        if field.name not in _POOLED_FIELDS
        and getattr(diagonal, field.name) != getattr(default, field.name)
    ]
    if ignored:
        raise ValueError(
            "PooledStreaming updates its pooled estimates every round; leave these "
            f"DiagonalAdaptation fields at their defaults: {', '.join(ignored)}."
        )
    if acceptance == "late_symmetric":
        raise ValueError(
            'PooledStreaming has no final window: use acceptance "mean" or "symmetric".'
        )
    if not restart_dual:
        raise ValueError("PooledStreaming does not use dual averaging: omit restart_dual.")
    if queue.dataset is not None and np.unique(np.asarray(queue.dataset)).size > 1:
        raise ValueError("PooledStreaming requires every chain to share one dataset.")
    if width < n_jobs:
        raise ValueError(
            "PooledStreaming requires every chain to run at once: one lane per job."
        )


def warmup(
    logdensity,
    jobs: Jobs,
    *,
    window_evaluations=None,
    diagonal=None,
    structured=None,
    schedule=None,
    acceptance="mean",
    restart_dual=True,
    target_acceptance=0.8,
    data=None,
    num_lanes=None,
    max_depth=10,
    uturn="stan",
) -> WarmupResult:
    """Learn an inverse mass and step size for each chain.

    A MetricFactor starts structured fitting. Set `structured=StructuredAdaptation()`
    to fit candidate frames from diagonal jobs too. Set `diagonal` for diagonal-only
    adaptation. Choose the stopping rule with a
    `FixedWindows` or `AdaptiveWindows` schedule. As shorthand, `window_evaluations`
    gives fixed per-chain gradient budgets, including the final step-size-only window.
    The default budgets are (1000, 2000, 1000). A chain always completes its trajectory.

    `acceptance` selects mean tree acceptance, symmetric acceptance, or symmetric
    acceptance only in the final window. `restart_dual` restarts dual averaging at
    metric-window boundaries. Sampling receives frozen parameters and independent keys.
    Per-window counts exclude initialization. Adaptive schedules leave unused metric
    windows at zero and store final calibration counts in the last column.
    As in `sample`, pass one shared dataset directly as `data`, or select rows
    from a table with `jobs.dataset`. The frozen jobs retain this choice.
    `uturn` selects the U-turn criterion of the warmup transitions, as in `sample`.
    A `CheckedDensity` raises `DensityCheckError` on a positive code during
    initialization or adaptation, including discarded transitions.
    """
    uturn_stan = _check_uturn(uturn)
    logdensity, queue, width, budgets, policy, schedule, max_depth = _prepare_warmup(
        logdensity,
        jobs,
        window_evaluations,
        diagonal,
        schedule,
        acceptance,
        restart_dual,
        target_acceptance,
        data,
        num_lanes,
        max_depth,
        structured,
    )
    data, shared_data = _prepare_data(data, queue)
    n_jobs, dim = queue.position.shape
    dtype = queue.position.dtype
    n_windows = len(budgets)
    lanes, chains = _empty_lanes(
        width,
        dim,
        dtype,
        max_depth,
        data,
        queue.inverse_mass,
        queue.chart,
        uturn_stan=uturn_stan,
        checked=isinstance(logdensity, CheckedDensity),
    )
    # Placeholders: the first refill replaces the state of every lane.
    stats = _initial_lanes(policy, schedule, lanes, chains)
    keys = np.empty_like(queue.key)
    learned = _centering(schedule) is not None
    frozen = Jobs(
        keys,
        np.empty_like(queue.position),
        np.empty_like(queue.step_size),
        jax.tree.map(np.empty_like, queue.inverse_mass),
        jobs.dataset,
        None if queue.chart is None else queue.chart.copy(),
    )
    counts = [np.empty((n_jobs, n_windows), np.int32) for _ in range(3)]
    refill, run = _compiled_warmup(
        logdensity, max_depth, policy, schedule, acceptance, restart_dual
    )
    next_job = 0
    active = np.zeros(width, bool)
    job_ids = np.zeros(width, np.int32)
    while next_job < n_jobs or active.any():
        assignment = _assignment(active, queue, next_job)
        if assignment is not None:
            take, ids, rows, next_job = assignment
            lanes, chains, stats, sample_keys, valid = refill(
                lanes, chains, stats, take, ids, rows, data, shared_data
            )
            _raise_if_failed(lanes, chains, start=True)
            bad = ids[take & ~np.asarray(valid)]
            if len(bad):
                raise ValueError(
                    f"Nonfinite initial log density or gradient for jobs {bad}."
                )
            active[take] = True
            job_ids[take] = ids[take]
            keys[ids[take]] = np.asarray(sample_keys)[take]
        lanes, stats = run(
            lanes,
            stats,
            chains,
            shared_data,
            jnp.asarray(budgets, jnp.int32),
            jnp.asarray(target_acceptance, dtype),
            next_job < n_jobs,
        )
        _raise_if_failed(lanes, chains)
        remaining = np.asarray(lanes.active)
        if isinstance(schedule, AdaptiveWindows):
            failed = job_ids[active & np.asarray(stats.failed)]
            if len(failed):
                raise RuntimeError(
                    f"Metric stability not reached within max_windows for jobs {failed}."
                )
        finished = np.flatnonzero(active & ~remaining)
        ids = job_ids[finished]
        frozen.position[ids] = np.asarray(lanes.proposal.position[finished])
        frozen.step_size[ids] = np.asarray(stats.step[finished])
        for output, values in zip(
            jax.tree.leaves(frozen.inverse_mass), jax.tree.leaves(stats.metric), strict=True
        ):
            output[ids] = np.asarray(values[finished])
        if learned:
            frozen.chart[ids] = np.asarray(stats.fit.chart[finished])
        for output, values in zip(
            counts, (stats.evaluations, stats.transitions, stats.divergences), strict=True
        ):
            output[ids] = np.asarray(values[finished])
        active = remaining.copy()
    return WarmupResult(frozen, *counts)
