"""Sampling-time step-size jitter: off by default, one factor per transition, the same
draws in any lane, and only for transitions after warmup."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from batched_nuts import (
    Jobs,
    PooledStreaming,
    lower_sample_batches,
    sample,
    sample_batches,
    warmup,
)

from targets import gaussian_jobs

DIM = 12
# On a unit Gaussian the leapfrog with step size eps rotates by 2 asin(eps / 2) per step,
# a period of 6.95 steps at 0.874: the trajectory nearly returns to its start when the
# doubling checks look, and NUTS often fails to stop at its U-turn.
RESONANT = 0.874


def isotropic(q):
    return -0.5 * jnp.sum(q**2)


def isotropic_jobs(n, step, seed=3):
    key, start = jax.random.split(jax.random.key(seed))
    return Jobs(
        jax.random.split(key, n),
        np.asarray(jax.random.normal(start, (n, DIM))),
        np.full(n, step),
        np.ones((n, DIM)),
    )


@pytest.mark.parametrize("uturn", ["stan", "numpyro"])
def test_zero_jitter_is_the_default(uturn):
    logdensity, jobs, data = gaussian_jobs()
    options = dict(data=data, max_depth=7, uturn=uturn)
    plain = sample(logdensity, jobs, 12, **options)
    zero = sample(logdensity, jobs, 12, step_jitter=0.0, **options)
    np.testing.assert_array_equal(zero.position, plain.position)
    np.testing.assert_array_equal(zero.num_integration_steps, plain.num_integration_steps)


@pytest.mark.parametrize("num_lanes", [1, 5])
def test_jittered_draws_do_not_depend_on_the_lane(num_lanes):
    logdensity, jobs, data = gaussian_jobs()
    options = dict(data=data, max_depth=7, step_jitter=0.2)
    all_at_once = sample(logdensity, jobs, 12, **options)
    queued = sample(logdensity, jobs, 12, num_lanes=num_lanes, **options)
    np.testing.assert_array_equal(queued.position, all_at_once.position)
    np.testing.assert_array_equal(
        queued.num_integration_steps, all_at_once.num_integration_steps
    )
    plain = sample(logdensity, jobs, 12, data=data, max_depth=7)
    assert not np.array_equal(all_at_once.position, plain.position)


def test_jitter_breaks_the_u_turn_resonance_of_an_isotropic_gaussian():
    """Without Stan's checks across the middle of each block (`uturn="numpyro"`), the
    resonance makes trajectories many times longer; jitter avoids it (see test_uturn)."""
    jobs = isotropic_jobs(32, RESONANT)
    plain = sample(isotropic, jobs, 300, uturn="numpyro")
    jittered = sample(isotropic, jobs, 300, step_jitter=0.2, uturn="numpyro")
    assert plain.num_integration_steps.mean() > 3 * jittered.num_integration_steps.mean()


def test_jittered_sampling_keeps_the_target():
    n = 64
    draws = sample(isotropic, isotropic_jobs(n, 0.8, seed=4), 400, step_jitter=0.3)
    x = draws.position[:, 50:]
    chain_means = x.mean(axis=1)  # independent chains
    standard_error = chain_means.std(axis=0, ddof=1) / np.sqrt(n)
    assert (np.abs(chain_means.mean(axis=0)) < 4 * standard_error).all()
    assert np.abs(np.mean(x**2, axis=(0, 1)) - 1).max() < 0.1


def test_stream_jitters_sampling_like_sample_but_not_warmup():
    """With a schedule, warmup is the same with or without the jitter, and the stream's
    draws are those of sample() with the same jitter from warmup()'s frozen jobs."""
    n = 12
    jobs = isotropic_jobs(n, 0.3, seed=8)
    options = dict(schedule=PooledStreaming(), max_depth=6)
    fit = warmup(isotropic, jobs, **options)
    freeze = int(fit.num_evaluations[0, 0])
    reference = sample(isotropic, fit.jobs, 200, max_depth=6, step_jitter=0.3)

    def stream(step_jitter):
        events, seen = [], np.zeros(n, int)
        for batch in sample_batches(
            isotropic, jobs, on_warmup=events.extend, max_rounds=freeze + 300,
            buffer_size=48, step_jitter=step_jitter, **options,
        ):  # fmt: skip
            r = batch.records
            if step_jitter:
                np.testing.assert_allclose(
                    r.position, reference.position[r.job, r.draw], atol=1e-11
                )
            seen += np.bincount(r.job, minlength=n)
        return events, seen

    events, seen = stream(0.3)
    assert (seen > 0).all()
    plain_events, _ = stream(0.0)
    frozen = lambda events: sorted((e.job, e.round) for e in events if e.frozen)
    assert frozen(events) == frozen(plain_events) == [(j, freeze) for j in range(n)]


def test_lowering_accepts_the_jitter():
    lowered = lower_sample_batches(
        isotropic, isotropic_jobs(4, 0.5), max_rounds=10, step_jitter=0.1
    )
    assert lowered is not None


@pytest.mark.parametrize("bad", [-0.1, 1.0, np.nan, np.inf])
def test_validation(bad):
    jobs = isotropic_jobs(2, 0.5)
    with pytest.raises(ValueError, match="step_jitter"):
        sample(isotropic, jobs, 2, step_jitter=bad)
    with pytest.raises(ValueError, match="step_jitter"):
        next(iter(sample_batches(isotropic, jobs, max_rounds=5, step_jitter=bad)))
    with pytest.raises(TypeError, match="step_jitter"):
        sample(isotropic, jobs, 2, step_jitter=True)
