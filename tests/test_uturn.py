"""The U-turn criterion: Stan's by default, that of NumPyro and `blackjax.nuts` on request.

On a unit Gaussian every direction oscillates with the same leapfrog period,
2 pi / (2 asin(eps / 2)) steps: 6.95 at step size 0.874. A trajectory then nearly
returns to its start just when the doubling checks look, and without Stan's checks across
the middle of each block NUTS often misses its U-turn.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from batched_nuts import Jobs, PooledStreaming, sample, sample_batches, warmup
from batched_nuts.nuts import _advance, _begin_next, _empty_lanes, _start_lanes, _step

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


def turns(momenta):
    """Stan's criterion on a stretch of trajectory, with a unit metric."""
    total = np.sum(momenta, axis=0)
    return momenta[0] @ total <= 0 or momenta[-1] @ total <= 0


def checks(momenta, left):
    """The whole stretch, and across its middle: each part with one leaf of the other."""
    if len(momenta) == 2:
        return turns(momenta), False, False
    return turns(momenta), turns(momenta[: left + 1]), turns(momenta[left - 1 :])


@pytest.mark.parametrize("max_depth", (1, 2, 3, 7))
def test_every_decision_is_that_of_stans_rule_read_literally(max_depth):
    """`_advance` makes the checks from running sums and a few stored leaves. Here every
    leaf's momentum is kept, and each block is checked from its own leaves."""
    n, rounds = 96, 1000

    def density(q, *_):  # a funnel: its curvature varies, so later parts turn sooner
        return -0.5 * (q[0] / 2) ** 2 - 0.5 * (q[1] * jnp.exp(-q[0])) ** 2 - q[0]

    lanes, chains = _empty_lanes(n, 2, jnp.zeros(0).dtype, max_depth, None)
    keys = jax.random.split(jax.random.key(17), n)
    chains = chains._replace(
        key=keys, step_size=jnp.linspace(0.05, 0.9, n), inverse_mass=jnp.ones((n, 2))
    )
    lanes = _start_lanes(density, lanes, chains, jnp.ones((n, 2)))

    @jax.vmap
    def step(chain, lane):
        new, record, ended, sub_done, end, _ = _advance(density, max_depth, chain, lane)
        seen = dict(
            first=lane.num_steps == 0,
            origin=lane.left.momentum,
            forward=lane.direction > 0,
            depth=lane.depth,
            momentum=end.momentum,
            ended=ended,
            sub_done=sub_done,
            turning=record.is_turning,
            divergent=record.is_divergent,
        )
        return _begin_next(chain, new, ended, sub_done), seen

    _, seen = jax.lax.scan(lambda x, _: step(chains, x), lanes, length=rounds)
    seen = jax.tree.map(np.asarray, seen)
    merged, only = 0, np.zeros(3, int)
    for lane in range(n):
        trajectory, subtree = None, []
        for t in range(rounds):
            now = {name: value[t, lane] for name, value in seen.items()}
            if now["first"] and not subtree:
                trajectory = [now["origin"]]
            subtree.append(now["momentum"])
            size = len(subtree)
            # The blocks of 2, 4, 8, ... leaves that end at this leaf.
            blocks = [2**k for k in range(1, 12) if size % 2**k == 0]
            found = [checks(subtree[-b:], b // 2) for b in blocks]
            turning = np.any(found)
            assert now["sub_done"] == (
                turning or now["divergent"] or size == 2 ** now["depth"]
            )
            if not now["sub_done"]:
                continue
            merged += 1
            # In the order of time, whichever end was extended.
            old = trajectory if now["forward"] else trajectory[::-1]
            whole = old + subtree
            # Reversed time changes the sign of no product in the criterion.
            whole_turning = any(checks(whole, len(old)))
            # Count the decisions that rest on a single kind of check within the subtree.
            if turning and (size < 2 ** now["depth"] or not whole_turning):
                kinds = np.any(found, axis=0)
                only += kinds & (kinds.sum() == 1)
            turning = turning or whole_turning
            if size == 2 ** now["depth"]:
                assert now["turning"] == turning
            assert now["ended"] == (
                turning or now["divergent"] or now["depth"] + 1 == max_depth
            )
            trajectory, subtree = (whole if now["forward"] else whole[::-1]), []
    assert merged > 500
    # Some decisions rest on each of the two checks across the middle alone.
    assert max_depth < 4 or (only[1:] >= 10).all()


def test_the_checks_across_the_middle_stay_cheap():
    """Every round compares the new leaf with the whole table of stored ones, which is a
    large part of the sampler's own work. Stan's checks once made that part 2.6 times as
    long as without them, and rounds of a cheap density 11 to 29% slower on a GPU."""

    def cost(max_depth, uturn_stan):
        n, dim = 4, 1000
        lanes, chains = _empty_lanes(
            n, dim, jnp.float32, max_depth, None, uturn_stan=uturn_stan
        )
        step = jax.vmap(partial(_step, lambda q, *_: isotropic(q), max_depth))
        compiled = jax.jit(step).lower(chains, lanes).compile()
        return compiled.cost_analysis()["flops"] / (n * dim)

    stan, numpyro = (cost(10, rule) - cost(8, rule) for rule in (True, None))
    assert numpyro > 0
    assert stan < 1.6 * numpyro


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
