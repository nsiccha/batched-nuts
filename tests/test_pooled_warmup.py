"""Pooled metric windows: AdaptiveWindows(pooled=True)."""

from functools import partial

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
from batched_nuts.warmup import _initial, _pool_windows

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


def batched_pool_state(n, d, metric):
    """Initial batched adaptation state for pooled windows, as warmup builds it."""
    position = jnp.zeros((n, d))
    return jax.vmap(
        partial(_initial, n_windows=3, policy=DiagonalAdaptation(), pooled=True)
    )(position, position, jnp.full(n, 0.5), jnp.asarray(metric))


def test_pool_windows_takes_the_median_of_the_closing_chains():
    n, d = 5, 4
    rng = np.random.default_rng(0)
    metric = np.exp(rng.normal(size=(n, d)))
    stats = batched_pool_state(n, d, metric)
    seen = rng.normal(size=(n, d))
    seen_fit = rng.normal(size=(n, d))
    seen[4] = 40.0  # one chain far off: the median ignores it
    seen_fit[4] = -40.0
    seen_fit[1, 2] = np.nan  # an unidentified coordinate drops out of its median only
    fresh = np.ones(n, bool)  # every chain closes, the outlier included
    previous = rng.normal(size=d)
    weight = np.array([10.0, 12.0, 9.0, 11.0, 3.0])
    pool = stats.fit._replace(
        fresh=jnp.asarray(fresh),
        seen=jnp.asarray(seen),
        seen_fit=jnp.asarray(seen_fit),
        seen_weight=jnp.asarray(weight),
        shape=jnp.broadcast_to(jnp.asarray(previous), (n, d)),
    )
    schedule = AdaptiveWindows(pooled=True, tolerance=2.0)
    out = jax.jit(lambda s: _pool_windows(s, DiagonalAdaptation(), schedule))(
        stats._replace(fit=pool)
    ).fit

    candidate = np.median(seen, axis=0)
    fit_log = np.nanmedian(seen_fit, axis=0)
    log_old = np.log(metric).mean(axis=0)
    share = weight.sum() / (weight.sum() + 3.0)
    expected = np.exp(log_old + share * (fit_log - log_old))
    change = 0.5 * (candidate - previous)
    span = change.max() - change.min()
    assert not np.asarray(out.fresh).any()
    np.testing.assert_allclose(np.asarray(out.metric), np.broadcast_to(expected, (n, d)))
    np.testing.assert_allclose(np.asarray(out.shape), np.broadcast_to(candidate, (n, d)))
    np.testing.assert_allclose(np.asarray(out.span), span)
    assert (np.asarray(out.stable) == (span < np.log(2.0))).all()
    assert np.abs(candidate).max() < 5 and np.abs(fit_log).max() < 5  # outlier ignored

    # Chains that did not close keep their state; a round without a close is a no-op.
    fresh[2:] = False
    pool = pool._replace(fresh=jnp.asarray(fresh))
    out = _pool_windows(stats._replace(fit=pool), DiagonalAdaptation(), schedule).fit
    np.testing.assert_array_equal(np.asarray(out.metric)[2:], metric[2:])
    candidate = np.median(seen[:2], axis=0)
    np.testing.assert_allclose(np.asarray(out.shape)[0], candidate)
    idle = pool._replace(fresh=jnp.zeros(n, bool))
    out = _pool_windows(stats._replace(fit=idle), DiagonalAdaptation(), schedule).fit
    for a, b in zip(jax.tree.leaves(out), jax.tree.leaves(idle), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_pooled_chains_share_every_window_and_its_decision():
    """With one leapfrog per trajectory every chain closes in the same round and installs
    the pooled result one trajectory later, in the same round as every other chain."""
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
    np.testing.assert_allclose(metric[0], SCALES**2, rtol=0.5)

    events = []
    for _ in sample_batches(
        gaussian, jobs, on_warmup=events.extend, max_rounds=2000, **options
    ):
        pass
    last = len(schedule.lengths()) - 1
    closes = closes_by_window(events, last)
    assert len(closes) >= 2
    for window in sorted(closes):
        rows = sorted(closes[window], key=lambda e: e.job)
        assert [e.job for e in rows] == list(range(n))
        assert len({e.round for e in rows}) == 1
        assert len({e.stable for e in rows}) == 1
        assert len({e.stability_range for e in rows}) == 1
    assert rows[0].stable  # the last metric window passed the pooled test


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
