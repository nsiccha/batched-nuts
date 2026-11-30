"""Charts as runtime data (`Jobs.chart`) and PooledStreaming's online partial centering."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from batched_nuts import Centering, Jobs, PooledStreaming, sample, sample_batches, warmup
from batched_nuts.nuts import Proposal
from batched_nuts.warmup import _centering_target, _rechart


def charted(model, groups, prior, declared):
    """`model`, written with its effects in the `declared` chart, as a density in chart c:
    effects `c * mu + z * exp(c * log_scale)` (the benchmark harness's `to_model`)."""
    groups = np.asarray(groups)

    def density(q, c, *data):
        mu, log_scale = (jnp.broadcast_to(x, groups.shape) for x in prior(q))
        delta = (declared - c) * log_scale
        x = declared * mu + (q[groups] - c * mu) * jnp.exp(delta)
        return model(q.at[groups].set(x), *data) + jnp.sum(delta)

    return density


# A two-family hierarchy: population (mu_a, mu_b, log s_a, log s_b), then J rows of
# (a_j, b_j) effects, each observed with noise SIGMA.
J, SIGMA = 5, 0.3
GROUPS = 4 + np.arange(2 * J).reshape(J, 2)
Y = np.random.default_rng(0).normal(size=(J, 2))


def two_family_prior(q):
    return q[0:2], q[2:4]


def two_family(x):  # centered model coordinates
    mu, log_s, effects = x[0:2], x[2:4], x[GROUPS]
    population = -0.5 * jnp.sum(mu**2 / 4) - 0.5 * jnp.sum(log_s**2)
    effect = jnp.sum(-0.5 * ((effects - mu) / jnp.exp(log_s)) ** 2 - log_s)
    return population + effect - 0.5 * jnp.sum(((Y - effects) / SIGMA) ** 2)


def test_rechart_is_the_density_in_the_new_chart():
    density = charted(two_family, GROUPS, two_family_prior, 1.0)
    centering = Centering(GROUPS, two_family_prior)
    rng = np.random.default_rng(3)
    for _ in range(4):
        q = jnp.asarray(rng.normal(size=4 + 2 * J))
        old, new = rng.uniform(size=GROUPS.shape), rng.uniform(size=GROUPS.shape)
        logp, grad = jax.value_and_grad(density)(q, old)
        moved = _rechart(centering, Proposal(q, logp, grad, 0.0, 0.0), old, new)
        expected, expected_grad = jax.value_and_grad(density)(moved.position, new)
        np.testing.assert_allclose(moved.logdensity, expected, rtol=1e-12)
        np.testing.assert_allclose(moved.grad, expected_grad, rtol=1e-10, atol=1e-12)
        np.testing.assert_array_equal(moved.position[:4], q[:4])


def test_centering_rule_is_the_initializers():
    """moments/centering_rule.py's c_target, with the relative variance v exp(-2 c l) of
    an effect whose data precision is lambda: 1 / (1 + lambda exp(2 l))."""

    def reference(v_chart, log_scale, sd, c, z_low=3.29):
        c_info = np.clip(1 - v_chart * np.exp(-2 * c * log_scale), 0, 1)
        ratio = np.exp(2 * z_low * sd)
        safe = np.where(c_info > 0, c_info, 1)
        return np.where(c_info > 0, 1 / (1 + ratio * (1 - c_info) / safe), 0)

    rng = np.random.default_rng(1)
    precision = np.r_[0.0, np.exp(rng.normal(0, 3, 50))]
    log_scale, sd, c = rng.normal(size=51), rng.uniform(0, 1, 51), rng.uniform(size=51)
    v_chart = np.exp(2 * c * log_scale) / (1 + precision * np.exp(2 * log_scale))
    np.testing.assert_allclose(
        _centering_target(precision, log_scale, sd, 3.29),
        reference(v_chart, log_scale, sd, c),
        rtol=1e-10,
        atol=1e-15,
    )


def funnel(x):
    v, y = x[0], x[1:]
    return -(v**2) / 18 - 0.5 * jnp.sum(y**2) * jnp.exp(-v) - 0.5 * y.size * v


def funnel_prior(q):
    return jnp.zeros(()), 0.5 * q[0]


def funnel_jobs(n, seed=1):
    rng = np.random.default_rng(seed)
    v = 3 * rng.normal(size=n)
    start = np.c_[v, rng.normal(size=(n, 9)) * np.exp(v / 2)[:, None]]  # exact draws
    return Jobs(
        jax.random.split(jax.random.key(seed), n),
        start,
        np.full(n, 0.1),
        np.ones((n, 10)),
        chart=np.ones((n, 9)),  # declared centered: the funnel's worst chart
    )


def test_a_funnel_without_data_learns_to_be_noncentered():
    groups = np.arange(1, 10)
    density = charted(funnel, groups, funnel_prior, 1.0)
    schedule = PooledStreaming(centering=Centering(groups, funnel_prior))
    fit = warmup(density, funnel_jobs(32), schedule=schedule, max_depth=7)
    frozen = fit.jobs.chart[0]
    np.testing.assert_array_equal(
        fit.jobs.chart, np.broadcast_to(frozen, fit.jobs.chart.shape)
    )
    assert np.all(frozen < 0.1)
    metric = np.asarray(fit.jobs.inverse_mass)
    np.testing.assert_array_equal(metric, np.broadcast_to(metric[0], metric.shape))
    np.testing.assert_array_equal(fit.jobs.step_size, fit.jobs.step_size[0])
    assert fit.num_evaluations.max() < 50_000
    draws = sample(density, fit.jobs, 200, max_depth=7)
    assert abs(draws.acceptance_rate.mean() - 0.8) < 0.1
    assert draws.is_divergent.mean() < 0.01


def test_precise_data_learns_to_be_centered():
    rng = np.random.default_rng(2)
    groups = 2 + np.arange(8)
    y = rng.normal(0, 1, 8) + rng.normal(0, 0.05, 8)

    def model(x):  # centered model coordinates
        mu, log_tau, theta = x[0], x[1], x[2:]
        prior = -(mu**2) / 50 - 0.5 * log_tau**2
        effect = jnp.sum(-0.5 * ((theta - mu) / jnp.exp(log_tau)) ** 2 - log_tau)
        return prior + effect - 0.5 * jnp.sum(((y - theta) / 0.05) ** 2)

    def prior(q):
        return q[0], q[1]

    density = charted(model, groups, prior, 1.0)
    n = 16
    start = np.c_[rng.normal(0, 0.3, n), rng.normal(0, 0.3, n), rng.normal(size=(n, 8))]
    jobs = Jobs(
        jax.random.split(jax.random.key(4), n),
        start,
        np.full(n, 0.05),
        np.ones((n, 10)),
        chart=np.zeros((n, 8)),  # starts noncentered, z ~ N(0, 1)
    )
    schedule = PooledStreaming(centering=Centering(groups, prior))
    fit = warmup(density, jobs, schedule=schedule, max_depth=7)
    assert np.all(fit.jobs.chart > 0.9)


def test_a_fixed_chart_is_runtime_data_of_the_density():
    scales = np.array([0.5, 1.0, 2.0])
    chart = np.array([0.3, -1.0, 2.0])

    def density(q, c, data):
        return -0.5 * jnp.sum(((q - c * data) / scales) ** 2)

    n = 6
    jobs = Jobs(
        jax.random.split(jax.random.key(0), n),
        np.random.default_rng(0).normal(size=(n, 3)),
        np.full(n, 0.7),
        np.ones((n, 3)),
    )
    data = np.array([1.0, 2.0, 3.0])
    bound = sample(lambda q, d: density(q, chart, d), jobs, 50, data=data)
    charted_jobs = jobs._replace(chart=np.broadcast_to(chart, (n, 3)))
    draws = sample(density, charted_jobs, 50, data=data)
    np.testing.assert_allclose(draws.position, bound.position, rtol=1e-12, atol=1e-12)
    no_data = sample(lambda q, c: density(q, c, data), charted_jobs, 50)
    np.testing.assert_allclose(no_data.position, bound.position, rtol=1e-12, atol=1e-12)


def test_streamed_draws_carry_the_frozen_chart():
    groups = np.arange(1, 10)
    density = charted(funnel, groups, funnel_prior, 1.0)
    jobs = funnel_jobs(16, seed=5)
    options = dict(schedule=PooledStreaming(centering=Centering(groups, funnel_prior)))
    fit = warmup(density, jobs, max_depth=6, **options)
    seen = 0
    for batch in sample_batches(
        density, jobs, max_rounds=int(fit.num_evaluations.max()) + 300,
        rounds_per_batch=150, max_depth=6, **options,
    ):  # fmt: skip
        r = batch.records
        np.testing.assert_array_equal(
            r.chart, np.broadcast_to(fit.jobs.chart[0], r.chart.shape)
        )
        seen += len(r.job)
    assert seen > 0


def test_centering_validation():
    for bad in (dict(groups=[]), dict(groups=[1, 1]), dict(groups=[-1]), dict(z_low=-1.0)):
        with pytest.raises(ValueError):
            Centering(**{"groups": [1, 2], "prior": funnel_prior, **bad})
    with pytest.raises(TypeError):
        Centering([1, 2], prior=None)
    with pytest.raises(TypeError):
        PooledStreaming(centering="chart")
    groups = np.arange(1, 10)
    density = charted(funnel, groups, funnel_prior, 1.0)
    jobs = funnel_jobs(4)
    schedule = PooledStreaming(centering=Centering(groups, funnel_prior))
    for change, message in (
        (dict(chart=None), "jobs.chart of shape"),
        (dict(chart=np.ones((4, 8))), "jobs.chart of shape"),
        (dict(chart=np.full((4, 9), 1.5)), r"\[0, 1\]"),
    ):
        with pytest.raises(ValueError, match=message):
            warmup(density, jobs._replace(**change), schedule=schedule)
    reads = PooledStreaming(centering=Centering(groups, lambda q: (q[1], 0.5 * q[0])))
    with pytest.raises(ValueError, match="must not read"):
        warmup(density, jobs, schedule=reads)
    beyond = PooledStreaming(centering=Centering(np.arange(1, 11), funnel_prior))
    with pytest.raises(ValueError, match="beyond the position"):
        warmup(density, jobs._replace(chart=np.ones((4, 10))), schedule=beyond)
