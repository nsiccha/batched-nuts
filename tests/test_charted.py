"""`charted_module`: PooledStreaming's centering for a charted JAX module (the protocol of
ReactiveKernelsPPL's `jax_source(built, plan; cells)`), on a hand-written module."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from batched_nuts import Jobs, PooledStreaming, charted_module, warmup

J, K, N = 6, 2, 60
RNG = np.random.default_rng(5)
X = RNG.normal(size=(J, K))
G = RNG.integers(0, J, size=N)
Y = RNG.normal(size=N) + 2.0 * X[G, 0]

# Packed layout (column-major within a block): beta[K], log_tau, log_sigma, log_omega[2],
# z[J] (noncentered, target 0) and w[J, 2] (centered, target 1).
LAYOUT = {}
_at = 0
for _name, _dims in (
    ("beta", (K,)),
    ("log_tau", ()),
    ("log_sigma", ()),
    ("log_omega", (2,)),
    ("z", (J,)),
    ("w", (J, 2)),
):
    _size = int(np.prod(_dims, dtype=int))
    LAYOUT[_name] = {"start": _at, "stop": _at + _size, "dims": list(_dims)}
    _at += _size
DIM = _at


def block(q, name):
    e = LAYOUT[name]
    return jnp.reshape(q[e["start"] : e["stop"]], tuple(e["dims"]), order="F")


def make_module(cells):
    targets = {c["name"]: c["target"] for c in cells}

    def endpoints(q, chart):
        return {
            "z": {"location": X @ block(q, "beta"), "log_scale": block(q, "log_tau")},
            "w": {
                "location": 0.0,
                "log_scale": jnp.broadcast_to(block(q, "log_omega"), (J, 2)),
            },
        }

    def mapped(q, chart, inverse):
        ends = endpoints(q, chart)
        shift = 0.0
        for name, t in targets.items():
            e = LAYOUT[name]
            dims = tuple(e["dims"])
            loc, ls = (
                jnp.broadcast_to(ends[name][k], dims) for k in ("location", "log_scale")
            )
            c = jnp.broadcast_to(chart[name], dims)
            a, b = (c, t) if not inverse else (t, c)  # from chart a to chart b
            new = b * loc + jnp.exp(b * ls) * (block(q, name) - a * loc) * jnp.exp(-a * ls)
            q = q.at[e["start"] : e["stop"]].set(jnp.ravel(new, order="F"))
            shift = shift + jnp.sum((t - c) * ls)
        return q, shift

    def model(m):
        beta, log_tau, log_sigma = (
            block(m, "beta"),
            block(m, "log_tau"),
            block(m, "log_sigma"),
        )
        log_omega, z, w = block(m, "log_omega"), block(m, "z"), block(m, "w")
        prior = -0.5 * jnp.sum(beta**2) - 0.5 * log_tau**2 - jnp.exp(log_sigma) + log_sigma
        prior += -0.5 * jnp.sum(log_omega**2) - 0.5 * jnp.sum(z**2)
        prior += jnp.sum(-0.5 * (w / jnp.exp(log_omega)) ** 2 - log_omega)
        effect = X @ beta + jnp.exp(log_tau) * z
        mean = effect[G] + w[G, 0] - w[G, 1]
        return prior + jnp.sum(-0.5 * ((Y - mean) / jnp.exp(log_sigma)) ** 2 - log_sigma)

    def log_density(q, chart):
        m, shift = mapped(q, chart, False)
        return model(m) + shift

    return SimpleNamespace(
        CELLS=cells,
        parameters=lambda prepared: LAYOUT,
        dimension=lambda prepared: DIM,
        endpoints=lambda q, chart: endpoints(q, chart),
        log_density=log_density,
        to_model=lambda q, chart: mapped(q, chart, False)[0],
        from_model=lambda u, chart: mapped(u, chart, True)[0],
        model=model,
    )


CELLS = [{"name": "z", "target": 0.0, "level": 1}, {"name": "w", "target": 1.0, "level": 1}]


def test_groups_chart_and_prior_follow_the_cells():
    module = make_module(CELLS)
    m = charted_module(module, {})
    z, w = LAYOUT["z"], LAYOUT["w"]
    np.testing.assert_array_equal(
        m.centering.groups,
        np.r_[np.arange(z["start"], z["stop"]), np.arange(w["start"], w["stop"])],
    )
    np.testing.assert_array_equal(m.target, np.r_[np.zeros(J), np.ones(2 * J)])
    c = np.arange(3 * J) / (3 * J)
    chart = m.chart(c)
    assert chart["z"].shape == (J,) and chart["w"].shape == (J, 2)
    np.testing.assert_array_equal(chart["w"][:, 1], c[2 * J :])  # column-major
    q = jnp.asarray(RNG.normal(size=DIM))
    location, log_scale = m.centering.prior(q)
    ends = module.endpoints(q, chart)
    np.testing.assert_allclose(location[:J], ends["z"]["location"])
    np.testing.assert_allclose(log_scale[:J], np.full(J, q[LAYOUT["log_tau"]["start"]]))
    np.testing.assert_allclose(log_scale[J:], np.ravel(ends["w"]["log_scale"], order="F"))


def test_the_density_is_the_modules_in_every_chart():
    module = make_module(CELLS)
    m = charted_module(module, {})
    q = jnp.asarray(RNG.normal(size=DIM))
    # At the authored centering the chart coordinates are the model's.
    np.testing.assert_allclose(m.density(q, m.target), module.model(q), rtol=1e-12)
    np.testing.assert_allclose(m.to_model(q, m.target), q, rtol=1e-12)
    # Elsewhere: the same model point, with the log Jacobian sum((t - c) * s).
    c = RNG.uniform(size=3 * J)
    u = m.to_model(q, c)
    np.testing.assert_allclose(m.from_model(u, c), q, rtol=1e-10, atol=1e-12)
    _, log_scale = m.centering.prior(q)
    np.testing.assert_allclose(
        m.density(q, c), module.model(u) + np.sum((m.target - c) * log_scale), rtol=1e-12
    )


def test_pooled_streaming_learns_the_cells_chart():
    module = make_module(CELLS)
    m = charted_module(module, {})
    n = 16
    jobs = Jobs(
        jax.random.split(jax.random.key(3), n),
        0.1 * np.random.default_rng(1).normal(size=(n, DIM)),
        np.full(n, 0.1),
        np.ones((n, DIM)),
        chart=np.broadcast_to(m.target, (n, 3 * J)).copy(),
    )
    fit = warmup(
        m.density, jobs, schedule=PooledStreaming(centering=m.centering), max_depth=7
    )
    final = np.asarray(fit.jobs.chart)
    assert final.shape == (n, 3 * J)
    assert np.all((final >= 0) & (final <= 1))
    assert np.all(final == final[0])  # one pooled chart
    assert not np.allclose(final[0], m.target)


def test_unsupported_modules_are_refused():
    with pytest.raises(ValueError, match="level-1"):
        charted_module(make_module([dict(CELLS[0]), dict(CELLS[1], level=2)]), {})
    with pytest.raises(ValueError, match="no cells"):
        charted_module(make_module([]), {})
    bad = make_module(CELLS)
    bad.parameters = lambda prepared: dict(LAYOUT, w=dict(LAYOUT["w"], dims=[J]))
    with pytest.raises(ValueError, match="dims"):
        charted_module(bad, {})
