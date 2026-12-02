"""Deterministic pooled-warmup contracts; no density evaluations or sampling."""

import importlib
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from batched_nuts import (
    DiagonalAdaptation,
    Jobs,
    PooledStreaming,
    lower_sample_batches,
    sample_batches,
    warmup,
)
from batched_nuts.warmup import (
    Moments,
    _initial,
    _own_sums,
    _standard_error,
    _start_stream,
    _update_stream,
)

POLICY = DiagonalAdaptation(estimator="position_score", shrinkage=0.0)
update = jax.jit(
    jax.vmap(partial(_update_stream, policy=POLICY, tolerance=1.1), axis_name="lanes")
)


def initial(n=3):
    position = jnp.zeros((n, 1))
    stats = jax.vmap(partial(_initial, n_windows=1, policy=POLICY, streaming=True))(
        position, position, jnp.full(n, 0.5), jnp.ones((n, 1))
    )
    return _start_stream(stats, jnp.ones(n, bool)).fit


def sums(fit):
    return jax.tree.map(lambda x: x.sum(axis=0), jax.vmap(_own_sums)(fit))


@pytest.mark.parametrize("entry", [warmup, sample_batches, lower_sample_batches])
@pytest.mark.parametrize("n", [1, 2])
def test_chain_count_checked_before_device_setup(monkeypatch, entry, n):
    class Prepared(Exception):
        pass

    def no_device_work(*args, **kwargs):
        raise Prepared

    def no_density(*args):
        pytest.fail("Preflight must not evaluate the density.")

    for module in ("batched_nuts.warmup", "batched_nuts.stream"):
        monkeypatch.setattr(
            importlib.import_module(module), "_prepare_data", no_device_work
        )
    jobs = Jobs(np.zeros((n, 2), np.uint32), np.zeros((n, 1)), np.ones(n), np.ones((n, 1)))
    expected = ValueError if n == 1 else Prepared
    message = "at least two chains" if n == 1 else None
    with pytest.raises(expected, match=message):
        result = entry(no_density, jobs, schedule=PooledStreaming())
        if entry is sample_batches:
            next(result)


def test_pooled_and_chain_moments_agree_after_moving_means_and_forgetting():
    fit = initial()
    rounds = [
        (np.array([[1.0, -2], [3, -6], [0, 0]]), np.zeros((3, 2)), np.array([1.0, 1, 0])),
        (np.array([[9.0, 4], [-2, 8], [5, -1]]), np.ones((3, 2)), np.array([2.0, 0, 1])),
        (
            np.array([[-3.0, 1], [6, 2], [7, 3]]),
            np.full((3, 2), 0.5),
            np.array([0.0, 3, 1]),
        ),
    ]
    history, clock = [], 0.0
    for mean, var, weight in rounds:
        keep = clock / (clock + weight.sum())
        history = [(m, v, w * keep) for m, v, w in history]
        history.append((mean, var, weight))
        clock += weight.sum()
        fit, *_ = update(
            fit,
            Moments(jnp.asarray(mean), jnp.asarray(var)),
            jnp.asarray(weight),
            jnp.ones(3),
            jnp.full(3, 4.0),
        )
        total = sum(w.sum() for _, _, w in history)
        pooled_mean = sum((w[:, None] * m).sum(0) for m, _, w in history) / total
        pooled_var = (
            sum((w[:, None] * (v + (m - pooled_mean) ** 2)).sum(0) for m, v, w in history)
            / total
        )
        np.testing.assert_allclose(fit.moments.mean, np.broadcast_to(pooled_mean, (3, 2)))
        np.testing.assert_allclose(fit.moments.var, np.broadcast_to(pooled_var, (3, 2)))
        np.testing.assert_allclose(fit.weight, total)
        contribution = fit.own_weight[:, None] * (
            fit.own_moments.var + (fit.own_moments.mean - fit.moments.mean) ** 2
        )
        np.testing.assert_allclose(contribution.sum(0), total * pooled_var, rtol=1e-12)
        for lane in range(3):
            own_weight = sum(w[lane] for _, _, w in history)
            np.testing.assert_allclose(fit.own_weight[lane], own_weight)
            if own_weight:
                own_mean = sum(w[lane] * m[lane] for m, _, w in history) / own_weight
                own_var = (
                    sum(
                        w[lane] * (v[lane] + (m[lane] - own_mean) ** 2)
                        for m, v, w in history
                    )
                    / own_weight
                )
                np.testing.assert_allclose(fit.own_moments.mean[lane], own_mean)
                np.testing.assert_allclose(fit.own_moments.var[lane], own_var, atol=1e-14)
        if len(history) == 1:
            # Old pre-update-mean scatter gave 5 here, although pooled variance is 1.
            assert fit.moments.var[0, 0] == 1
            np.testing.assert_array_equal(contribution[:, 0], [1, 1, 0])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_excluded_nonfinite_evidence_is_an_exact_noop(bad):
    fit = initial()
    mean = jnp.array([[1.0, -2], [3, -6], [bad, bad]])
    var = jnp.zeros((3, 2)).at[2].set(bad)
    weight = jnp.array([1.0, 1, 0])
    reports = jnp.array([1.0, 1, 0])
    implied = jnp.array([4.0, 4, bad])
    actual, *_ = update(fit, Moments(mean, var), weight, reports, implied)
    expected, *_ = update(
        fit,
        Moments(mean.at[2].set(0), var.at[2].set(0)),
        weight,
        reports,
        implied.at[2].set(0),
    )
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(a, b)
    empty, *_ = update(
        actual,
        Moments(jnp.full((3, 2), bad), jnp.full((3, 2), bad)),
        jnp.zeros(3),
        jnp.zeros(3),
        jnp.full(3, bad),
    )
    for a, b in zip(jax.tree.leaves(empty), jax.tree.leaves(actual), strict=True):
        np.testing.assert_array_equal(a, b)
    # Included invalid evidence must remain visible, rather than silently dropping a chain.
    invalid, *_ = update(fit, Moments(mean, var), jnp.ones(3), reports, implied)
    assert not np.isfinite(np.asarray(invalid.moments.var)).all()
    assert not np.isfinite(_standard_error(sums(invalid), POLICY))


def test_proportional_score_cancels_paired_uncertainty():
    position = jnp.array([1.0, 3, 7])
    mean = jnp.stack((position, -2 * position), axis=1)
    fit, *_ = update(
        initial(),
        Moments(mean, jnp.zeros_like(mean)),
        jnp.ones(3),
        jnp.ones(3),
        jnp.full(3, 4.0),
    )
    paired = _standard_error(sums(fit), POLICY)
    position_error = _standard_error(sums(fit), DiagonalAdaptation(estimator="position"))
    assert paired < 1e-14
    assert position_error > 0.1
    # Changing units and origins of both coordinates preserves the cluster influences.
    scale, offset = jnp.array([4.0, -3]), jnp.array([5.0, 7])

    def affine(moments):
        return Moments(offset + scale * moments.mean, scale**2 * moments.var)

    transformed = fit._replace(
        moments=affine(fit.moments), own_moments=affine(fit.own_moments)
    )
    for a, b in zip(
        jax.tree.leaves(sums(transformed)), jax.tree.leaves(sums(fit)), strict=True
    ):
        np.testing.assert_allclose(a, b, atol=1e-15, rtol=1e-12)
    # Breaking the pairing gives a positive error; cancellation is not a blanket zero.
    mean = mean.at[:, 1].set(jnp.array([1.0, 7, 3]))
    unrelated, *_ = update(
        initial(),
        Moments(mean, jnp.zeros_like(mean)),
        jnp.ones(3),
        jnp.ones(3),
        jnp.full(3, 4.0),
    )
    assert _standard_error(sums(unrelated), POLICY) > 0.1
