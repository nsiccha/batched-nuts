"""The U-turn criterion: Stan's by default, that of NumPyro and `blackjax.nuts` on request.

On a unit Gaussian every direction oscillates with the same leapfrog period,
2 pi / (2 asin(eps / 2)) steps: 6.95 at step size 0.874. A trajectory then nearly
returns to its start just when the doubling checks look, and without Stan's checks across
the middle of each block NUTS often misses its U-turn.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from batched_nuts import Jobs, PooledStreaming, sample, sample_batches, warmup

DIM = 12

# CmdStan 2.40 on this target (12-dimensional unit Gaussian, unit metric, fixed step size,
# no adaptation; 4 chains of 2,000 draws, the first 100 of each left out): the shares of
# trajectories with 3 and with 7 leapfrog steps, which are all but under 1% of them.
CMDSTAN = {0.80: (0.26, 0.74), 0.874: (0.485, 0.515), 0.88: (0.508, 0.492)}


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


@pytest.mark.parametrize("step", sorted(CMDSTAN))
def test_stan_criterion_matches_cmdstan_trajectory_lengths(step):
    draws = sample(isotropic, isotropic_jobs(32, step), 300)
    steps = draws.num_integration_steps[:, 20:]
    for length, share in zip((3, 7), CMDSTAN[step], strict=True):
        assert abs(np.mean(steps == length) - share) < 0.03
    assert abs(np.mean(draws.position[:, 20:] ** 2) - 1) < 0.03


def test_numpyro_criterion_misses_u_turns_at_the_resonant_step_size():
    jobs = isotropic_jobs(32, 0.874)
    stan = sample(isotropic, jobs, 300)
    numpyro = sample(isotropic, jobs, 300, uturn="numpyro")
    assert numpyro.num_integration_steps.mean() > 4 * stan.num_integration_steps.mean()
    assert (stan.num_integration_steps < 15).all()


def test_warmup_and_stream_take_the_criterion():
    jobs = isotropic_jobs(8, 0.3)
    options = dict(schedule=PooledStreaming(), max_depth=6)
    for uturn in ("stan", "numpyro"):
        fit = warmup(isotropic, jobs, uturn=uturn, **options)
        assert np.isfinite(fit.jobs.step_size).all()
        batches = sample_batches(isotropic, jobs, max_rounds=200, uturn=uturn, **options)
        assert sum(len(b.records.job) for b in batches) > 0


def test_validation():
    jobs = isotropic_jobs(2, 0.5)
    with pytest.raises(ValueError, match="uturn"):
        sample(isotropic, jobs, 2, uturn="blackjax")
    with pytest.raises(ValueError, match="uturn"):
        warmup(isotropic, jobs, uturn="Stan")
    with pytest.raises(ValueError, match="uturn"):
        next(iter(sample_batches(isotropic, jobs, max_rounds=5, uturn=None)))
