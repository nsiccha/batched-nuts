"""Pooled metric windows: AdaptiveWindows(pooled=True)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from batched_nuts import (
    AdaptiveWindows,
    Branch,
    Branching,
    DiagonalAdaptation,
    Jobs,
    MetricFactor,
    StructuredAdaptation,
    sample_batches,
    warmup,
)

SCALES = np.array([0.3, 1.0, 3.0])


def gaussian(q):
    return -0.5 * jnp.sum((q / SCALES) ** 2)


def jobs_for(n, seed=5, inverse_mass=None):
    key, start = jax.random.split(jax.random.key(seed))
    if inverse_mass is None:
        inverse_mass = np.exp(np.linspace(-1, 1, n))[:, None] * np.ones((n, 3))
    return Jobs(
        jax.random.split(key, n),
        np.asarray(jax.random.uniform(start, (n, 3), minval=-2, maxval=2)),
        np.full(n, 0.2),
        inverse_mass,
    )


def closes_by_window(events, last):
    closes = {}
    for e in events:
        if e.window_closed and e.window < last:
            closes.setdefault(e.window, []).append(e)
    return closes


def test_default_schedule_is_unpooled():
    assert AdaptiveWindows() == AdaptiveWindows(pooled=False)
    with pytest.raises(TypeError, match="pooled must be a boolean"):
        AdaptiveWindows(pooled=1)


def test_pooled_metric_is_the_within_chain_pool_of_every_chain():
    """With one leapfrog per trajectory every chain closes and installs in the same round,
    so the installed diagonal can be recomputed from each chain's window evidence."""
    n = 6
    jobs = jobs_for(n)
    schedule = AdaptiveWindows(
        first_window=16,
        growth=2,
        clock="transitions",
        tolerance=1.5,
        max_windows=6,
        final_window=8,
        pooled=True,
    )
    options = dict(schedule=schedule, max_depth=1)
    trained = warmup(gaussian, jobs, **options)
    metric = np.asarray(trained.jobs.inverse_mass)
    np.testing.assert_array_equal(metric, np.broadcast_to(metric[0], metric.shape))

    events = []
    for _ in sample_batches(
        gaussian,
        jobs,
        on_warmup=events.extend,
        include_window_evidence=True,
        max_rounds=2000,
        **options,
    ):
        pass
    last = len(schedule.lengths()) - 1
    closes = closes_by_window(events, last)
    assert len(closes) >= 2
    current = np.asarray(jobs.inverse_mass)
    previous_shape = None
    for window in sorted(closes):
        rows = sorted(closes[window], key=lambda e: e.job)
        assert [e.job for e in rows] == list(range(n))
        assert len({e.round for e in rows}) == 1  # one shared close and install round
        weights = np.array([e.evidence.weight for e in rows], float)
        position = weights @ np.array([e.evidence.position_variance for e in rows])
        gradient = weights @ np.array([e.evidence.gradient_variance for e in rows])
        total = weights.sum()
        shape = 0.5 * (np.log(position / total) - np.log(gradient / total))
        log_old = np.log(current).mean(axis=0)
        fitted = np.exp(log_old + total / (total + 3.0) * (shape - log_old))
        if previous_shape is not None:
            change = 0.5 * (shape - previous_shape)
            span = change.max() - change.min()
            for e in rows:
                np.testing.assert_allclose(e.stability_range, span, rtol=1e-10)
                assert e.stable == (span < np.log(schedule.tolerance))
        previous_shape = shape
        current = np.broadcast_to(fitted, current.shape)
    np.testing.assert_allclose(metric[0], current[0], rtol=1e-10)


def test_pooled_windows_wait_for_every_chain_and_each_trajectory():
    n = 8
    jobs = jobs_for(n, seed=9)
    schedule = AdaptiveWindows(
        first_window=40, growth=2, clock="gradients", max_windows=5, pooled=True
    )
    trained = warmup(gaussian, jobs, schedule=schedule, max_depth=5)
    budgets = schedule.lengths()
    last = len(budgets) - 1
    metric = np.asarray(trained.jobs.inverse_mass)
    np.testing.assert_array_equal(metric, np.broadcast_to(metric[0], metric.shape))
    used = trained.num_transitions[:, :last] > 0
    assert (used == used[0]).all()  # every chain runs the same metric windows
    for w in np.flatnonzero(used[0]):
        assert (trained.num_evaluations[:, w] >= budgets[w]).all()
    assert (trained.num_transitions[:, last] >= budgets[last]).all()

    events = []
    for _ in sample_batches(
        gaussian, jobs, schedule=schedule, max_depth=5, on_warmup=events.extend,
        max_rounds=4000,
    ):  # fmt: skip
        pass
    closes = closes_by_window(events, last)
    frozen = [e for e in events if e.frozen]
    assert sorted(e.job for e in frozen) == list(range(n))
    assert len({e.round for e in frozen}) > 1  # the final window is per chain
    for window, rows in closes.items():
        assert sorted(e.job for e in rows) == list(range(n))
        rounds = [e.round for e in rows]
        assert len(set(rounds)) > 1  # each chain installs when its trajectory ends
        # The window closed after the last chain spent its budget, so no chain installs
        # before every chain has done so.
        started = max(e.round - e.num_evaluations for e in rows)
        assert min(rounds) >= started + budgets[window]
        assert len({e.stable for e in rows}) == 1
        assert len({e.stability_range for e in rows}) == 1


def test_pooled_diagonal_is_closer_than_each_chains_own_at_the_same_budget():
    n = 16
    jobs = jobs_for(n, seed=21, inverse_mass=np.ones((n, 3)))
    diagonal = DiagonalAdaptation(estimator="position")
    errors = {}
    for pooled in (False, True):
        schedule = AdaptiveWindows(
            first_window=200, max_windows=2, tolerance=1e6, pooled=pooled
        )
        trained = warmup(gaussian, jobs, schedule=schedule, diagonal=diagonal, max_depth=6)
        log_error = np.log(np.asarray(trained.jobs.inverse_mass)) - 2 * np.log(SCALES)
        errors[pooled] = np.sqrt(np.mean(log_error**2))
    assert errors[True] < 0.5 * errors[False]


def test_pooled_stream_branches_children_from_frozen_chains():
    n = 4
    jobs = jobs_for(n, seed=3)
    schedule = AdaptiveWindows(first_window=60, max_windows=4, pooled=True)

    def choose(batch, parents, room):
        ready = [p for p in parents if p.draw_round is not None]
        return [Branch(p.job, p.draw_round) for p in ready[:room]] if ready else []

    policy = Branching(jax.random.key(8), ready_target=2, max_chains=n + 2, choose=choose)
    children, draws = [], 0
    for batch in sample_batches(
        gaussian, jobs, schedule=schedule, branching=policy, max_rounds=3000,
        rounds_per_batch=100, max_depth=5,
    ):  # fmt: skip
        children.extend(batch.branches)
        draws += len(batch.records.job)
        assert np.isfinite(batch.records.position).all()
    assert len(children) == 2 and draws > 0


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(dataset=np.array([0, 0, 1, 1])), "share one dataset"),
        (dict(num_lanes=2), "every chain to run at once"),
        (dict(diagonal=DiagonalAdaptation(memory="overlapping")), '"window"'),
        (dict(diagonal=DiagonalAdaptation(update_interval=5)), '"window"'),
        (dict(structured=StructuredAdaptation()), "diagonal metric"),
        (dict(factor=True), "diagonal metric"),
    ],
)
def test_pooled_validation(change, message):
    n = 4
    jobs = jobs_for(n)
    options = dict(schedule=AdaptiveWindows(pooled=True))
    density = gaussian
    if "dataset" in change:
        jobs = jobs._replace(dataset=change.pop("dataset"))
        data = np.zeros((2, 1))
        options["data"] = data

        def density(q, _):
            return gaussian(q)

    if change.pop("factor", False):
        jobs = jobs._replace(
            inverse_mass=MetricFactor.from_low_rank(
                np.ones((n, 3)), np.zeros((n, 3, 1)), np.ones((n, 1, 1))
            )
        )
    options.update(change)
    with pytest.raises(ValueError, match=message):
        warmup(density, jobs, **options)
