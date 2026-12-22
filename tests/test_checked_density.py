"""Model checks belong to evaluations, including those that leave no draw."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from batched_nuts import (
    Branch,
    Branching,
    CheckedDensity,
    DensityCheckError,
    DiagonalAdaptation,
    FixedWindows,
    Jobs,
    PooledStreaming,
    lower_sample_batches,
    sample,
    sample_batches,
    warmup,
)


def jobs(n=2, step=0.5):
    return Jobs(
        jax.random.split(jax.random.key(1), n),
        np.zeros((n, 1)),
        np.full(n, step),
        np.ones((n, 1)),
    )


def normal(q):
    return -jnp.sum(q**2) / 2


def flat(q):
    return jnp.zeros((), q.dtype)


def gradient_check(q):
    bad = jnp.abs(q[0]) > 1.5
    return normal(q), jnp.where(bad, jnp.nan, -q), jnp.int32(jnp.where(bad, 23, -1))


def test_rejected_gradient_only_and_empty_warmup_batch():
    initial = jobs(8, step=2.0)
    target = CheckedDensity(gradient_check)
    schedule = FixedWindows((2,), 2, clock="transitions")
    events = []
    with pytest.raises(DensityCheckError) as err:
        next(
            sample_batches(
                target,
                initial,
                max_depth=1,
                on_warmup=events.extend,
                schedule=schedule,
                rounds_per_batch=1,
            )
        )
    assert err.value.failures == ((3, 23, "warmup", 1), (7, 23, "warmup", 1))
    assert events == []

    # A divergence with no positive code keeps the old point. Replaying only
    # retained points would see no failed check.
    def unreported(q):
        value, gradient, _ = gradient_check(q)
        return value, gradient, jnp.int32(0)

    draws = sample(CheckedDensity(unreported), initial, 1, max_depth=1)
    failed = np.flatnonzero(draws.is_divergent[:, 0])
    assert failed.size
    np.testing.assert_array_equal(draws.position[failed, 0], initial.position[failed])
    with pytest.raises(DensityCheckError) as err:
        sample(target, initial, 1, max_depth=1)
    assert err.value.failures == tuple((i, 23, "sampling", 1) for i in failed)


def test_first_positive_per_job_across_transitions_and_negative_codes():
    # On a flat target every one-step transition keeps its endpoint. Identify
    # those endpoints independently and flag different rounds in one transfer.
    initial = jobs()
    points = sample(flat, initial, 4, max_depth=1).position[:, :, 0]

    def evaluate(q, row):
        matches = jnp.isclose(q[0], row["points"])
        code = jnp.where(matches.any(), row["codes"][jnp.argmax(matches)], 0)
        return flat(q), jnp.zeros_like(q), code

    data = dict(points=points, codes=np.array([[0, -4, 17, 91], [0, 5, 6, 7]], np.int32))
    initial = initial._replace(dataset=np.arange(2))
    batches = sample_batches(
        CheckedDensity(evaluate), initial, max_depth=1, max_rounds=4, data=data
    )
    earlier = next(batches)
    assert earlier.num_rounds == 1
    with pytest.raises(DensityCheckError) as err:
        next(batches)
    assert err.value.failures == ((0, 17, "sampling", 3), (1, 5, "sampling", 2))
    np.testing.assert_array_equal(earlier.records.position[:, 0], points[:, 0])


def test_rejected_subtree_and_ordinary_divergences():
    # The second doubling on a flat target reaches twice the first displacement
    # in either direction. A divergence there discards the entire second subtree.
    initial = jobs(4)
    first = sample(flat, initial, 1, max_depth=1)
    limits = 1.5 * np.abs(first.position[:, 0, 0])

    def evaluate(q, row):
        bad = jnp.abs(q[0]) > row["limit"]
        value = jnp.where(bad, row["value"], 0.0)
        return value, jnp.zeros_like(q), jnp.where(bad, row["code"], jnp.int32(0))

    data = dict(
        limit=limits,
        value=np.array([np.nan, -np.inf, -1e6, np.nan]),
        code=np.zeros(4, np.int32),
    )
    initial = initial._replace(dataset=np.arange(4))
    target = CheckedDensity(evaluate)
    draws = sample(target, initial, 1, max_depth=2, data=data)
    assert draws.is_divergent.all()
    assert (draws.num_integration_steps > 1).all()
    np.testing.assert_array_equal(draws.position, first.position)
    with pytest.raises(DensityCheckError) as err:
        sample(
            target,
            initial,
            1,
            max_depth=2,
            data={**data, "code": np.array([3, 0, -1, 8], np.int32)},
        )
    assert err.value.failures == tuple(
        (i, code, "sampling", draws.num_integration_steps[i, 0])
        for i, code in [(0, 3), (3, 8)]
    )


@pytest.mark.parametrize("stream", [True, False])
def test_unbounded_pooled_warmup_stops_on_a_positive_code(stream):
    def evaluate(q):
        return normal(q), -q, jnp.int32(q[0] != 0)

    args = CheckedDensity(evaluate), jobs()
    with pytest.raises(DensityCheckError) as err:
        if stream:
            next(sample_batches(*args, schedule=PooledStreaming()))
        else:
            warmup(*args, schedule=PooledStreaming())
    assert err.value.failures == ((0, 1, "warmup", 1), (1, 1, "warmup", 1))


def test_mixed_loop_dates_a_check_before_freeze_and_one_after():
    # Job 0 rejects every move and freezes in round 2. Job 1 takes three
    # leapfrogs per transition, so its first window closes in round 3.
    initial = jobs()._replace(dataset=np.arange(2))
    opts = dict(
        data=np.arange(2),
        schedule=FixedWindows((1,), 1),
        max_depth=2,
        diagonal=DiagonalAdaptation(estimator="fixed"),
    )

    def density(q, job):
        return jnp.where((job == 0) & (q[0] != 0), -jnp.inf, 0.0)

    trained = warmup(density, initial, **opts)
    np.testing.assert_array_equal(trained.num_evaluations.sum(1), [2, 6])
    # Job 0 starts its first sampling transition at 0 with this momentum.
    key = jax.random.split(jax.random.fold_in(trained.jobs.key[0], 0))[0]
    distance = abs(jax.random.normal(key, (1,))[0] * trained.jobs.step_size[0])

    def evaluate(q, job):
        bad = jnp.where(job == 0, jnp.isclose(abs(q[0]), distance), q[0] != 0)
        return density(q, job), jnp.zeros_like(q), jnp.int32(bad)

    with pytest.raises(DensityCheckError) as err:
        next(sample_batches(CheckedDensity(evaluate), initial, max_rounds=3, **opts))
    assert err.value.failures == ((0, 1, "sampling", 3), (1, 1, "warmup", 1))


def test_event_only_return_and_admission_wait_for_checks():
    def evaluate(q):
        return flat(q), jnp.zeros_like(q), jnp.int32(q[0] != 0)

    def unexpected(*args):
        pytest.fail("the affected round must not reach a callback")

    with pytest.raises(DensityCheckError) as err:
        next(
            sample_batches(
                CheckedDensity(evaluate),
                jobs(1),
                max_depth=1,
                schedule=FixedWindows((1,), 1),
                on_warmup=unexpected,
                branching=Branching(jax.random.key(1), 1, 2, unexpected),
            )
        )
    assert err.value.failures == ((0, 1, "warmup", 1),)


def test_checked_starts_and_refills_use_job_ids_before_nonfinite_validation():
    def evaluate(q, chart, data):
        code = jnp.int32(jnp.where(chart == data, 42, 0))
        return jnp.where(code > 0, jnp.nan, normal(q)), -q, code

    initial = jobs(3)._replace(chart=np.arange(3.0))
    target = CheckedDensity(evaluate)
    opts = dict(data=np.array(2.0), max_depth=1)
    schedule = FixedWindows((1,), 1)
    with pytest.raises(DensityCheckError) as err:
        sample(target, initial, 1, num_lanes=2, **opts)
    assert err.value.failures == ((2, 42, "initial", 1),)
    with pytest.raises(DensityCheckError) as err:
        warmup(target, initial, num_lanes=2, schedule=schedule, **opts)
    assert err.value.failures == ((2, 42, "initial", 2),)
    with pytest.raises(DensityCheckError) as err:
        next(sample_batches(target, initial, schedule=schedule, **opts))
    assert err.value.failures == ((2, 42, "initial", 0),)


def test_padding_and_idle_lanes_cannot_report_checks():
    # Job 1 starts at 1. The unused refill row pairs job 0's position (0) with
    # job 1's data. Job 1 also keeps stepping after its own quota is reached.
    initial = jobs(3)._replace(position=np.arange(3.0)[:, None], dataset=np.arange(3))
    opts = dict(num_lanes=2, max_depth=1, data=np.arange(3))
    control = sample(lambda q, job: flat(q), initial, 1, **opts)
    endpoint = control.position[1, 0, 0]

    def evaluate(q, job):
        bad = (job == 1) & (q[0] != 1) & ~jnp.isclose(q[0], endpoint)
        return flat(q), jnp.zeros_like(q), jnp.int32(bad)

    result = sample(CheckedDensity(evaluate), initial, 1, **opts)
    np.testing.assert_array_equal(result.position, control.position)
    with pytest.raises(DensityCheckError) as err:
        sample(CheckedDensity(evaluate), initial, 2, **opts)
    assert err.value.failures == ((1, 1, "sampling", 2),)


def test_child_check_during_discarded_settling_keeps_stream_clock():
    initial = jobs(1)
    key = jax.random.key(28)
    parent = sample(flat, initial, 1, max_depth=1)
    child = initial._replace(
        position=parent.position[:, 0], key=jax.random.fold_in(key, 1)[None]
    )
    endpoint = sample(flat, child, 1, max_depth=1).position[0, 0, 0]

    def evaluate(q):
        return flat(q), jnp.zeros_like(q), jnp.int32(jnp.isclose(q[0], endpoint))

    policy = Branching(key, 1, 2, lambda *args: [Branch(0, 1, settle=2)])
    batches = sample_batches(
        CheckedDensity(evaluate), initial, max_depth=1, branching=policy, max_rounds=2
    )
    assert next(batches).branches[0].job == 1
    with pytest.raises(DensityCheckError) as err:
        next(batches)
    assert err.value.failures == ((1, 1, "sampling", 2),)


def test_failed_child_initialization_prevents_admission(monkeypatch):
    from batched_nuts.branching import _Branches

    # Inject a bad starting position at the point where a branch selects its
    # source. The child must be checked even though it has yet to take a step.
    source = _Branches.source

    def invalid_source(self, *args):
        point = source(self, *args)
        return point._replace(position=np.full_like(point.position, 100.0))

    monkeypatch.setattr(_Branches, "source", invalid_source)
    policy = Branching(jax.random.key(4), 1, 2, lambda *args: [Branch(0, 1)])
    stream = sample_batches(
        CheckedDensity(gradient_check), jobs(1, step=0.01), max_depth=1, branching=policy
    )
    with pytest.raises(DensityCheckError) as err:
        next(stream)
    assert err.value.failures == ((1, 23, "initial", 1),)


@pytest.mark.parametrize("code", [np.float32(0), np.uint32(1), np.array([1], np.int32)])
def test_code_must_be_one_signed_int32_per_evaluation(code):
    target = CheckedDensity(lambda q: (normal(q), -q, code))
    with pytest.raises(TypeError, match="scalar int32"):
        lower_sample_batches(target, jobs())
