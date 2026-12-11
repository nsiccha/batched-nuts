"""PooledStreaming: one online metric and step size for all chains, no windows."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from batched_nuts import (
    Branch,
    Branching,
    DiagonalAdaptation,
    Jobs,
    MetricFactor,
    PooledStreaming,
    StructuredAdaptation,
    lower_sample_batches,
    sample,
    sample_batches,
    warmup,
)
from batched_nuts.warmup import (
    Moments,
    _drop_step_evidence,
    _implied_inverse_step,
    _initial,
    _lane_median,
    _own_clocks,
    _own_sums,
    _pool_stream,
    _progress,
    _standard_error,
    _start_stream,
)

SCALES = np.exp(np.linspace(np.log(0.2), np.log(3.0), 6))


def gaussian(q):
    return -0.5 * jnp.sum((q / SCALES) ** 2)


def jobs_for(n, seed=5, spread=1.0):
    """Starts drawn near the target, as an initializer hands them off."""
    key, start, noise = jax.random.split(jax.random.key(seed), 3)
    position = spread * SCALES * np.asarray(jax.random.normal(start, (n, SCALES.size)))
    off = np.exp(np.asarray(jax.random.normal(noise, (SCALES.size,))))
    return Jobs(
        jax.random.split(key, n),
        position,
        np.full(n, 0.1),
        np.broadcast_to(SCALES**2 * off, (n, SCALES.size)).copy(),
    )


def test_schedule_validation():
    assert PooledStreaming().lengths() == (1,)
    for bad in (
        dict(tolerance=1.0),
        dict(tolerance=np.inf),
        dict(jitter=-0.1),
        dict(synchronize=-0.1),
        dict(synchronize=np.nan),
    ):
        with pytest.raises(ValueError):
            PooledStreaming(**bad)


@pytest.mark.parametrize("seed", [5, 6])
def test_many_chains_freeze_once_every_chain_has_doubled_its_evidence(seed):
    """With many chains the pooled evidence doubles in each early round because more
    chains report, mostly from the short trajectories that end first. Without the
    per-chain condition this run froze chains that had not completed one transition,
    with step sizes 8-11% off; on a 9-dimensional posterior at 1,024 chains, 0.84
    instead of 0.61."""
    fit = warmup(
        gaussian, jobs_for(256, seed=seed), schedule=PooledStreaming(), max_depth=6
    )
    assert fit.num_transitions.min() >= 2
    few = warmup(gaussian, jobs_for(32, seed=seed), schedule=PooledStreaming(), max_depth=6)
    assert abs(np.log(fit.jobs.step_size[0] / few.jobs.step_size[0])) < 0.05


def test_chains_share_one_metric_and_step_size_that_fit_the_target():
    n = 32
    fit = warmup(gaussian, jobs_for(n), schedule=PooledStreaming(), max_depth=6)
    metric = np.asarray(fit.jobs.inverse_mass)
    np.testing.assert_array_equal(metric, np.broadcast_to(metric[0], metric.shape))
    np.testing.assert_array_equal(fit.jobs.step_size, fit.jobs.step_size[0])
    shape = 0.5 * (np.log(metric[0]) - 2 * np.log(SCALES))
    assert shape.max() - shape.min() < 0.2  # coordinate scales up to a common factor
    # The pooled chains stop in the same round, so they spent the same gradients. A
    # chain whose own step size has just fallen below a quarter of the shared one (two
    # trajectories rejected outright) warms on with its own and takes the shared values
    # once it no longer is: over seeds 5 to 10, up to 3 of the 32, 1 to 5 rounds later.
    spent = fit.num_evaluations.sum(axis=1)
    assert fit.num_evaluations.shape == (n, 1)
    assert (spent > spent.min()).sum() <= n // 8
    assert spent.max() < 1000  # far less than one per-chain AdaptiveWindows window
    draws = sample(gaussian, fit.jobs, 200, max_depth=6)
    assert abs(draws.acceptance_rate.mean() - 0.8) < 0.08


def test_every_chain_starts_sampling_in_the_round_warmup_stops():
    """The stream's draws are those of sample() from warmup()'s frozen jobs, and each
    chain's first draw completes one trajectory after the common freeze round."""
    n = 12
    jobs = jobs_for(n, seed=8)
    options = dict(schedule=PooledStreaming(), max_depth=6)
    fit = warmup(gaussian, jobs, **options)
    freeze = int(fit.num_evaluations[0, 0])
    reference = sample(gaussian, fit.jobs, 300, max_depth=6)
    ends = freeze + reference.num_integration_steps.cumsum(axis=1)
    events = []
    seen = np.zeros(n, int)
    for batch in sample_batches(
        gaussian, jobs, on_warmup=events.extend, max_rounds=freeze + 400,
        rounds_per_batch=97, buffer_size=48, **options,
    ):  # fmt: skip
        r = batch.records
        np.testing.assert_allclose(
            r.position, reference.position[r.job, r.draw], atol=1e-11
        )
        np.testing.assert_array_equal(batch.completion_rounds, ends[r.job, r.draw])
        seen += np.bincount(r.job, minlength=n)
    assert (seen > 0).all()
    frozen = [e for e in events if e.frozen]
    assert sorted(e.job for e in frozen) == list(range(n))
    assert {e.round for e in frozen} == {freeze}
    assert all(e.stable and e.stability_range < np.log(1.1) for e in frozen)
    assert {e.evidence_source for e in frozen} == {"nuts"}
    assert not any(e.window_closed and not e.frozen for e in events)


def batched_stream_state(n, d, metric, step):
    position = jnp.zeros((n, d))
    stats = jax.vmap(
        partial(_initial, n_windows=1, policy=DiagonalAdaptation(), streaming=True)
    )(position, position, jnp.asarray(step), jnp.asarray(metric))
    return _start_stream(stats, jnp.ones(n, bool))


def test_pooled_moments_forgetting_and_step_estimate():
    """Two rounds of totals give the pooled moments about the common mean, with the
    first round's weight scaled by (first clock / second clock), and the step size at
    which the reported acceptance would meet the target."""
    n, d = 3, 2
    rng = np.random.default_rng(1)
    metric = np.exp(rng.normal(size=(n, d)))
    step = np.array([0.1, 0.2, 0.4])
    stats = batched_stream_state(n, d, metric, step)
    fit = jax.tree.map(lambda x: x[0], stats.fit)  # every lane holds the same values
    np.testing.assert_allclose(fit.prior, np.log(metric).mean(axis=0))
    np.testing.assert_allclose(fit.log_step, np.log(step).mean())
    target, policy = 0.8, DiagonalAdaptation(estimator="position", shrinkage=0.0)
    rounds = []
    for count in (4, 6):
        mean = rng.normal(size=(count, 2 * d))
        var = rng.uniform(0.5, 2.0, size=(count, 2 * d))
        steps = rng.uniform(0.1, 0.5, count)
        accept = rng.uniform(0.3, 1.0, count)
        rounds.append((mean, var, steps, accept))
        shift = mean - np.asarray(fit.moments.mean)
        implied = (1 - accept) / ((1 - target) * steps**2)
        totals = tuple(
            jnp.asarray(x)
            for x in (
                float(count),
                shift.sum(0),
                (var + shift**2).sum(0),
                float(count),
                implied.sum(),
            )
        )
        fit, held, *_ = _pool_stream(fit, totals, policy, 1.1)
        assert not held  # a first estimate, and one whose evidence has not doubled
    weight = np.r_[np.full(4, 4 / 10), np.ones(6)]
    mean = np.concatenate([r[0] for r in rounds])
    var = np.concatenate([r[1] for r in rounds])
    pooled_mean = (weight[:, None] * mean).sum(0) / weight.sum()
    pooled_var = (weight[:, None] * (var + (mean - pooled_mean) ** 2)).sum(0) / weight.sum()
    np.testing.assert_allclose(fit.moments.mean, pooled_mean)
    np.testing.assert_allclose(fit.moments.var, pooled_var)
    np.testing.assert_allclose(fit.weight, weight.sum())
    np.testing.assert_allclose(fit.log_metric, np.log(pooled_var[:d]))
    steps = np.concatenate([r[2] for r in rounds])
    accept = np.concatenate([r[3] for r in rounds])
    implied = (1 - accept) / ((1 - target) * steps**2)
    expected = (weight * implied).sum() / weight.sum()
    np.testing.assert_allclose(fit.inverse_step, expected)
    np.testing.assert_allclose(fit.log_step, -0.5 * np.log(expected))


def test_settling_needs_the_evidence_to_double_without_a_large_change():
    n, d = 2, 2
    stats = batched_stream_state(n, d, np.ones((n, d)), np.full(n, 0.5))
    fit = jax.tree.map(lambda x: x[0], stats.fit)
    policy = DiagonalAdaptation()
    # Identical evidence every round: the estimates never change after the first.
    one = (1.0, jnp.zeros(2 * d), jnp.ones(2 * d), 1.0, jnp.asarray(1 / 0.5**2))
    results = []
    for _ in range(6):
        fit, held, change, keep, _ = _pool_stream(fit, one, policy, 1.1)
        results.append((float(fit.count), bool(held), float(change)))
        assert float(keep) == (float(fit.count) - 1) / float(fit.count)
    # The first estimate starts the clock at 1; it settles once the clock reaches 2.
    assert [r[1] for r in results] == [False, True, True, True, True, True]
    assert all(r[2] < 1e-12 for r in results)
    # A round that moves the estimates restarts the count from its own clock.
    # One coordinate only: a change of every scale by one factor goes to the step size.
    squares = jnp.ones(2 * d).at[0].set(100.0)
    shifted = (1.0, jnp.zeros(2 * d), squares, 1.0, jnp.asarray(4.0))
    fit, held, change, *_ = _pool_stream(fit, shifted, policy, 1.1)
    assert not held and change > np.log(1.1)
    assert float(fit.metric_since) == float(fit.count) == 7.0
    # No new evidence: nothing changes, including the decision.
    empty = (0.0, jnp.zeros(2 * d), jnp.zeros(2 * d), 0.0, jnp.asarray(0.0))
    again, held, _, keep, step_keep = _pool_stream(fit, empty, policy, 1.1)
    assert not held and float(keep) == float(step_keep) == 1.0
    for a, b in zip(jax.tree.leaves(again), jax.tree.leaves(fit), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_an_estimate_that_moved_restarts_its_lagged_value():
    """After a move the step size is compared with itself from that round on. A lagged
    value that kept the earlier estimates held this one back until long after the clock
    had doubled."""
    n, d = 2, 2
    stats = batched_stream_state(n, d, np.ones((n, d)), np.full(n, 0.5))
    fit = jax.tree.map(lambda x: x[0], stats.fit)
    policy = DiagonalAdaptation(estimator="fixed")
    still = (1.0, jnp.zeros(2 * d), jnp.ones(2 * d))
    for _ in range(6):
        fit, held, *_ = _pool_stream(fit, (*still, 1.0, jnp.asarray(4.0)), policy, 1.1)
    assert held
    fit, held, change, *_ = _pool_stream(fit, (*still, 1.0, jnp.asarray(4e4)), policy, 1.1)
    assert not held and change > np.log(1.1)
    assert float(fit.step_since) == float(fit.step_count) == 7.0
    np.testing.assert_allclose(fit.step_lag, fit.log_step)
    # Every later trajectory reports the estimate itself, so it does not change again.
    for clock in range(8, 15):
        fit, held, change, *_ = _pool_stream(
            fit, (*still, 1.0, fit.inverse_step), policy, 1.1
        )
        assert float(change) < 1e-12
        assert bool(held) == (clock >= 14)


def test_a_trajectory_implies_at_most_four_times_its_own_step_size():
    """A trajectory accepted in full would imply an infinite step size. The first
    trajectories of chains that start far out are accepted in full, and the pooled
    estimate went from 0.38 to 1.6e7 on them."""
    step, target = 0.5, 0.8
    np.testing.assert_allclose(_implied_inverse_step(0.5, step, target), 0.5 / (0.2 * 0.25))
    for accepted in (1.0, 1 - 1e-12, 0.99):
        np.testing.assert_allclose(
            _implied_inverse_step(accepted, step, target), 1 / (4 * step) ** 2
        )
    assert _implied_inverse_step(0.98, step, target) > 1 / (4 * step) ** 2


def test_chains_that_start_far_out_settle_on_the_same_step_size():
    """Starts up to eight standard deviations out, in 50 dimensions with the metric
    fixed. Their first trajectories are accepted in full. Before 0.1.22 the pooled step
    size went from 0.38 to 1.6e7 on them, and warmup stopped after 34,000 transitions a
    chain and 12.7 million gradients; from starts near the target it took 4 to 9."""
    n, d = 16, 50
    scales = np.exp(np.linspace(-1.0, 1.0, d))

    def target(q):
        return -0.5 * jnp.sum((q / scales) ** 2)

    def run(position):
        jobs = Jobs(
            jax.random.split(jax.random.key(0), n),
            position,
            np.full(n, d**-0.25),
            np.ones((n, d)),
        )
        fixed = DiagonalAdaptation(estimator="fixed")
        return warmup(target, jobs, diagonal=fixed, schedule=PooledStreaming(), max_depth=6)

    rng = np.random.default_rng(0)
    far = run(3.0 * rng.standard_normal((n, d)))
    near = run(scales * rng.standard_normal((n, d)))
    assert far.num_transitions.max() < 200
    assert far.num_divergences.sum() < 100
    assert abs(np.log(far.jobs.step_size[0] / near.jobs.step_size[0])) < 0.15


def test_a_first_step_size_far_too_small_is_followed_within_tens_of_transitions():
    """Chains in place whose first step size is 1,000 times too small, in 50 dimensions
    with the metric fixed. A pooled mean of the implied 1 / step**2 climbs only in
    proportion to its evidence clock: 0.1.21 stopped after 86 to 209 transitions a chain
    here, and 0.1.22, whose trajectories imply at most four times their own step size,
    after 2,120 to 2,251. Each chain now runs its own step size, which a trajectory
    accepted in full raises by a factor 1.8."""
    n, d = 16, 50
    scales = np.exp(np.linspace(-1.0, 1.0, d))

    def target(q):
        return -0.5 * jnp.sum((q / scales) ** 2)

    def run(step):
        position = scales * np.random.default_rng(0).standard_normal((n, d))
        jobs = Jobs(
            jax.random.split(jax.random.key(0), n),
            position,
            np.full(n, step),
            np.ones((n, d)),
        )
        fixed = DiagonalAdaptation(estimator="fixed")
        return warmup(target, jobs, diagonal=fixed, schedule=PooledStreaming(), max_depth=6)

    small, large, near = run(1e-3 * d**-0.25), run(1e2 * d**-0.25), run(d**-0.25)
    assert small.num_transitions.max() < 60
    assert large.num_transitions.max() < 60
    for fit in (small, large):
        assert abs(np.log(fit.jobs.step_size[0] / near.jobs.step_size[0])) < 0.15


def test_a_chain_that_needs_another_step_size_does_not_hold_up_the_others():
    """A 20-dimensional standard normal whose other coordinates are 100 times narrower
    where the first is below -3. Seven chains start in place, one in the narrow part.
    Until 0.1.23 every warming chain used the pooled step size, a mean over all
    trajectory ends. The chain in the narrow part rejected at the others' step size and
    reported after every leapfrog step: with 16 chains the others warmed up for 719 to
    2,958 transitions each (3 seeds), without such a chain for 5 to 12."""
    n, d, draws = 8, 20, 200

    def target(q):
        narrow = jax.nn.sigmoid(40.0 * (-q[0] - 3.0))
        return -0.5 * jnp.sum(q**2) - 0.5 * 1e4 * narrow * jnp.sum(q[1:] ** 2)

    position = np.random.default_rng(2).standard_normal((n, d))
    position[:, 0] = np.abs(position[:, 0])
    position[0, 0] = -5.0
    position[0, 1:] *= 0.01
    jobs = Jobs(
        jax.random.split(jax.random.key(2), n),
        position,
        np.full(n, d**-0.25),
        np.ones((n, d)),
    )
    fixed = DiagonalAdaptation(estimator="fixed")
    options = dict(diagonal=fixed, schedule=PooledStreaming(), max_depth=8)
    fit = warmup(target, jobs, **options)
    spent = fit.num_evaluations[:, 0]
    assert (spent[1:] == spent[1]).all() and spent[1] < 200  # the others stop together
    assert spent[0] > 2 * spent[1]  # the chain from the narrow part warms on
    # It takes the others' step size once its own is at least a quarter of it.
    np.testing.assert_array_equal(fit.jobs.step_size, fit.jobs.step_size[0])
    assert 0.55 < fit.jobs.step_size[0] < 0.95
    # In the stream the others draw meanwhile: the draws of sample() from warmup()'s jobs.
    reference = sample(target, fit.jobs, draws, max_depth=8)
    ends = spent[:, None] + reference.num_integration_steps.cumsum(axis=1)
    events, early = [], 0
    for batch in sample_batches(
        target, jobs, on_warmup=events.extend, max_rounds=int(spent[0]) + 100,
        rounds_per_batch=97, buffer_size=48, **options,
    ):  # fmt: skip
        r, rounds = batch.records, batch.completion_rounds
        keep = r.draw < draws
        job, draw = r.job[keep], r.draw[keep]
        np.testing.assert_allclose(
            r.position[keep], reference.position[job, draw], atol=1e-10
        )
        np.testing.assert_array_equal(rounds[keep], ends[job, draw])
        early += int(((r.job > 0) & (rounds < spent[0])).sum())
    assert early > 100
    frozen = {e.job: e.round for e in events if e.frozen}
    assert frozen == {job: int(spent[job]) for job in range(n)}


@pytest.mark.parametrize("dtype, first", [(np.float64, 1e-250), (np.float32, 1e-25)])
def test_a_chain_whose_own_step_size_overflows_does_not_hold_up_the_others(dtype, first):
    """A step search can leave a chain that nothing helps at a tiny step size, such as
    1e-250. Below about 1e-154 (in float32, 5e-20) the chain's own 1 / step**2 is
    infinite. Until 0.1.25 that made the chains' median infinite, so no chain agreed
    with it and none fed the pool: in 3,000 rounds no chain stopped warming up and none
    kept a draw. The chain is now left out of the median: the others stop together and
    draw, and it warms on."""
    n = 8
    scales = SCALES.astype(dtype)

    def target(q):
        return -0.5 * jnp.sum((q / scales) ** 2)

    start = jobs_for(n)
    jobs = Jobs(
        start.key,
        start.position.astype(dtype),
        np.where(np.arange(n) == 0, first, start.step_size).astype(dtype),
        start.inverse_mass.astype(dtype),
    )
    events, kept = [], np.zeros(n, int)
    for batch in sample_batches(
        target, jobs, schedule=PooledStreaming(), max_depth=6, on_warmup=events.extend,
        max_rounds=1500, rounds_per_batch=500, buffer_size=64,
    ):  # fmt: skip
        np.add.at(kept, batch.records.job, 1)
    frozen = {e.job: e.round for e in events if e.frozen}
    assert sorted(frozen) == list(range(1, n))
    assert len(set(frozen.values())) == 1  # the others stop together
    assert kept[0] == 0 and (kept[1:] > 100).all()


def test_the_median_over_lanes_counts_only_the_lanes_taken():
    median = jax.vmap(_lane_median, axis_name="lanes")
    values = jnp.asarray([3.0, -1.0, 10.0, 0.5, 7.0, 100.0])
    take = jnp.asarray([True, True, True, True, True, False])
    np.testing.assert_allclose(median(values, take), 3.0, atol=1e-6)
    # The lower of the two middle values when their number is even.
    np.testing.assert_allclose(median(values, take.at[4].set(False)), 0.5, atol=1e-6)
    np.testing.assert_allclose(median(values, ~take), 100.0)


def test_the_median_over_lanes_takes_only_finite_values():
    """Until 0.1.25 one infinite value held every bisection midpoint at infinity: the
    median was infinite in every lane."""
    median = jax.vmap(_lane_median, axis_name="lanes")
    values = jnp.asarray([3.0, jnp.inf, -1.0, 10.0, -jnp.inf, 0.5, jnp.nan, 7.0])
    np.testing.assert_allclose(median(values, jnp.ones(8, bool)), 3.0, atol=1e-6)
    # The reporter's case: the chains' log own 1 / step**2, chain 0's first step 1e-250.
    step = jnp.asarray([1e-250, 0.3, 0.3, 0.25, 0.35, 0.3, 0.28, 0.32])
    log_own = jnp.log(jnp.exp(-2 * jnp.log(step)))  # as _initial and _stream_step
    assert log_own[0] == jnp.inf
    middle = median(log_own, jnp.ones(8, bool))
    np.testing.assert_allclose(middle, -2 * np.log(0.3), atol=1e-6)
    agree = np.abs(log_own - middle) <= 2 * np.log(4.0)
    np.testing.assert_array_equal(agree, np.arange(8) > 0)


def test_only_a_restart_drops_the_step_size_evidence():
    n = 4
    stats = batched_stream_state(n, 2, np.ones((n, 2)), np.full(n, 0.5))
    reports, steps = np.array([2.0, 3.0, 1.0, 4.0]), np.array([4.0, 9.0, 50.0, 8.0])
    fit = stats.fit._replace(
        own_reports=jnp.asarray(reports),
        own_steps=jnp.asarray(steps),
        step_weight=jnp.full(n, reports.sum()),
        inverse_step=jnp.full(n, steps.sum() / reports.sum()),
        step_count=jnp.full(n, 40.0),
    )
    drop = jax.vmap(_drop_step_evidence, axis_name="lanes")
    nobody = jnp.zeros(n, bool)
    jax.tree.map(np.testing.assert_array_equal, drop(fit, nobody), fit)
    # A restart drops all of it; the estimate stays until new evidence arrives.
    none = drop(fit, ~nobody)
    for field in (none.step_weight, none.step_count, none.own_reports, none.own_steps):
        np.testing.assert_array_equal(field, 0.0)
    np.testing.assert_array_equal(none.inverse_step, fit.inverse_step)


def test_chains_that_leave_the_pooled_range_now_and_then_settle():
    """Eight chains on a three-dimensional Cauchy (Student-t, one degree of freedom),
    aimed at a mean acceptance of 0.95. One trajectory rejected outright divides a
    chain's own step size by 3.9, so chains often leave the factor-four range around the
    chains' median for a few trajectories, and they need smaller steps far out. Until
    0.1.26 a chain that left took its step-size evidence with it while the step-size
    clock kept counting that evidence. Once the estimate moved, the clock asked for more
    reports than the pool kept, and no chain stopped warming up in 30,000 rounds (seeds 0
    and 1). Chains that leave now keep what they gave: over seeds 0 to 11 every chain
    stopped within 480 to 3,188 rounds."""
    n, d, nu = 8, 3, 1.0

    def target(q):
        return -0.5 * (nu + d) * jnp.log1p(jnp.sum(q**2) / nu)

    rng = np.random.default_rng(0)
    start = rng.standard_normal((n, d)) / np.sqrt(rng.chisquare(nu, n) / nu)[:, None]
    keys = jax.random.split(jax.random.key(0), n)
    jobs = Jobs(keys, start, np.full(n, 0.3), np.ones((n, d)))
    events = []
    for _ in sample_batches(
        target, jobs, diagonal=DiagonalAdaptation(estimator="fixed"),
        schedule=PooledStreaming(), max_depth=6, target_acceptance=0.95,
        on_warmup=events.extend, max_rounds=4000, rounds_per_batch=2000, buffer_size=32,
    ):  # fmt: skip
        pass
    frozen = {e.job for e in events if e.frozen}
    assert frozen == set(range(n))


def test_each_chains_count_starts_again_with_the_step_size_evidence():
    """Warmup waits until each pooled chain has doubled its completed transitions since
    an estimate last moved. The step-size clock starts again when its evidence is
    dropped because the chains' median moved by a factor of four, and so does each
    chain's count for it. In 0.1.23 that count ran from the start of warmup: a restart
    after a chain's thousandth transition asked it for a thousand more. With three chains
    whose acceptance statistics were noisy (standard deviation 0.2), another restart
    always came first, and warmup did not end in 20,000 rounds."""
    n = 3
    own = jax.vmap(_own_clocks, axis_name="lanes")
    old = batched_stream_state(n, 2, np.ones((n, 2)), np.full(n, 0.5)).fit._replace(
        metric_since=jnp.full(n, 1.0), step_since=jnp.full(n, 500.0)
    )
    step_moved = old._replace(step_since=jnp.full(n, 2.0))
    done = jnp.asarray([1000, 990, 1010], jnp.int32)
    ended, nobody = jnp.asarray([True, False, True]), jnp.zeros(n, bool)

    def still_short(fit, done):  # a later round in which nothing moved or ended
        return np.asarray(own(fit, fit, done, nobody, nobody)[1])

    # Without a restart a chain's count runs from the start of warmup.
    fit, short = own(step_moved, old, done, ended, nobody)
    np.testing.assert_array_equal(fit.own_step_since, [1001, 990, 1011])
    np.testing.assert_array_equal(fit.own_start, 0)
    assert short.all()
    assert still_short(fit, 2 * fit.own_step_since - 1).all()
    assert not still_short(fit, 2 * fit.own_step_since).any()

    # After a restart it runs from the chain's total then: two more transitions here.
    fit, short = own(step_moved, old, done, ended, ~nobody)
    np.testing.assert_array_equal(fit.own_start, done)
    np.testing.assert_array_equal(fit.own_step_since, [1001, 990, 1011])
    assert short.all()
    assert still_short(fit, done + 1).all()
    assert not still_short(fit, done + 2).any()
    # A count from before the restart does not carry over.
    assert not still_short(fit._replace(own_step_since=jnp.full(n, 900)), done + 2).any()

    # The metric's evidence does not start again, so neither does its count.
    metric_moved = fit._replace(metric_since=fit.metric_since + 1.0)
    later, short = own(metric_moved, fit, done + 5, nobody, nobody)
    np.testing.assert_array_equal(later.own_metric_since, done + 5)
    np.testing.assert_array_equal(later.own_start, done)
    assert short.all()
    assert still_short(later, 2 * (done + 5) - 1).all()
    assert not still_short(later, 2 * (done + 5)).any()


def test_standard_errors_treat_chains_as_clusters():
    """The pooled ratio sum(U_i) / sum(W_i) over chains i, with its cluster-robust error."""
    n, d = 5, 3
    rng = np.random.default_rng(4)
    stats = batched_stream_state(n, d, np.ones((n, d)), np.full(n, 0.5))
    weight = rng.uniform(1, 4, n)
    spread = rng.uniform(0.5, 2, (n, 2 * d)) * weight[:, None]
    reports = rng.uniform(1, 3, n)
    steps = rng.uniform(2, 6, n) * reports
    weight[4] = reports[4] = 0.0  # a chain without evidence is not a cluster
    spread[4] = steps[4] = 0.0
    fit = stats.fit._replace(
        own_weight=jnp.asarray(weight),
        own_moments=Moments(
            jnp.zeros_like(spread),
            jnp.asarray(spread / np.where(weight > 0, weight, 1)[:, None]),
        ),
        own_reports=jnp.asarray(reports),
        own_steps=jnp.asarray(steps),
        weight=jnp.full(n, weight.sum()),
        moments=Moments(
            jnp.zeros_like(spread),
            jnp.broadcast_to(spread.sum(0) / weight.sum(), spread.shape),
        ),
        step_weight=jnp.full(n, reports.sum()),
        inverse_step=jnp.full(n, steps.sum() / reports.sum()),
    )
    sums = jax.tree.map(lambda x: x.sum(axis=0), jax.vmap(_own_sums)(fit))

    def influences(u, w):
        ratio = u.sum(0) / w.sum()
        return (u / ratio - w.reshape((-1,) + (1,) * (u.ndim - 1))) / w.sum()

    def error(values):
        k = 4  # contributing chains
        return np.sqrt(k / (k - 1) * (values**2).sum(0))

    position, score = np.split(influences(spread, weight), 2, axis=1)
    step = 0.5 * error(influences(steps, reports))
    for estimator, scale in (
        ("position", 0.5 * error(position)),
        ("position_score", 0.25 * error(position - score)),
        ("fixed", np.zeros(d)),
    ):
        expected = max(step, scale.max())
        policy = DiagonalAdaptation(estimator=estimator)
        np.testing.assert_allclose(_standard_error(sums, policy), expected, rtol=1e-12)
    # One contributing chain gives no error estimate, and so no decision.
    single = jax.tree.map(lambda x: x.at[1:].set(jnp.zeros((), x.dtype)), fit)
    sums = jax.tree.map(lambda x: x.sum(axis=0), jax.vmap(_own_sums)(single))
    assert not np.isfinite(_standard_error(sums, DiagonalAdaptation()))


def test_progress_standardizes_completed_transitions_over_warming_lanes():
    progress = jax.vmap(_progress, axis_name="lanes")
    completed = jnp.array([10.0, 12, 14, 16, 100])
    warming = jnp.array([True, True, True, True, False])
    z = progress(completed, warming)
    deviation = completed[:4] - 13
    np.testing.assert_allclose(z[:4], deviation / np.sqrt(np.mean(deviation**2)), rtol=1e-6)
    assert z[4] == 2  # not in the mean or spread; clipped, and its step is never used
    lopsided = progress(jnp.array([0.0, 0, 0, 0, 0, 0, 0, 0, 0, 9]), jnp.ones(10, bool))
    assert lopsided[-1] == 2 and lopsided[0] == pytest.approx(-1 / 3)
    np.testing.assert_array_equal(progress(jnp.full(4, 7.0), jnp.ones(4, bool)), 0)


def test_jitter_and_symmetric_acceptance_freeze_one_shared_step():
    n = 16
    for options in (
        dict(jitter=0.3),
        dict(tolerance=1.2),
        dict(synchronize=0.3),
        dict(synchronize=0.3, jitter=0.3),
    ):
        acceptance = "symmetric" if "tolerance" in options else "mean"
        fit = warmup(
            gaussian,
            jobs_for(n, seed=3),
            schedule=PooledStreaming(**options),
            acceptance=acceptance,
            max_depth=6,
        )
        np.testing.assert_array_equal(fit.jobs.step_size, fit.jobs.step_size[0])
        assert np.isfinite(fit.jobs.step_size[0]) and fit.jobs.step_size[0] > 0.1


def test_stream_branches_children_from_frozen_chains_and_lowers():
    n = 4
    jobs = jobs_for(n, seed=3)

    def choose(batch, parents, room):
        ready = [p for p in parents if p.draw_round is not None]
        return [Branch(p.job, p.draw_round) for p in ready[:room]] if ready else []

    policy = Branching(jax.random.key(8), ready_target=2, max_chains=n + 2, choose=choose)
    children, draws = [], 0
    options = dict(schedule=PooledStreaming(), max_depth=5)
    for batch in sample_batches(
        gaussian, jobs, branching=policy, max_rounds=1500, rounds_per_batch=100,
        **options,
    ):  # fmt: skip
        children.extend(batch.branches)
        draws += len(batch.records.job)
        assert np.isfinite(batch.records.position).all()
    assert len(children) == 2 and draws > 0
    plans = lower_sample_batches(gaussian, jobs, **options)
    assert plans.round.compile() is not None


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(dataset=np.array([0, 0, 1, 1])), "share one dataset"),
        (dict(num_lanes=2), "every chain to run at once"),
        (dict(diagonal=DiagonalAdaptation(memory="overlapping")), "memory"),
        (dict(diagonal=DiagonalAdaptation(update_interval=5)), "update_interval"),
        (dict(diagonal=DiagonalAdaptation(include_initial=True)), "include_initial"),
        (dict(structured=StructuredAdaptation()), "diagonal metric"),
        (dict(factor=True), "diagonal metric"),
        (dict(acceptance="late_symmetric"), "no final window"),
        (dict(restart_dual=False), "dual averaging"),
    ],
)
def test_validation(change, message):
    n = 4
    jobs = jobs_for(n)
    options = dict(schedule=PooledStreaming())
    density = gaussian
    if "dataset" in change:
        jobs = jobs._replace(dataset=change.pop("dataset"))
        options["data"] = np.zeros((2, 1))

        def density(q, _):
            return gaussian(q)

    if change.pop("factor", False):
        jobs = jobs._replace(
            inverse_mass=MetricFactor.from_low_rank(
                np.ones((n, 6)), np.zeros((n, 6, 1)), np.ones((n, 1, 1))
            )
        )
    options.update(change)
    with pytest.raises(ValueError, match=message):
        warmup(density, jobs, **options)


def test_stream_refuses_window_evidence():
    with pytest.raises(ValueError, match="no metric windows"):
        next(
            sample_batches(
                gaussian,
                jobs_for(4),
                schedule=PooledStreaming(),
                on_warmup=lambda events: None,
                include_window_evidence=True,
            )
        )
