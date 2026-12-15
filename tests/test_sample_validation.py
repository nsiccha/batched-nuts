"""Sampling must validate its budget and step sizes before starting device work."""

import numpy as np
import pytest

from batched_nuts import (
    FixedWindows,
    Jobs,
    PooledStreaming,
    lower_sample_batches,
    nuts,
    sample,
    sample_batches,
    warmup,
)


def jobs(count=2, dtype=np.float64):
    return Jobs(
        np.zeros((count, 2), np.uint32),
        np.zeros((count, 3), dtype),
        np.ones(count, dtype),
        np.ones((count, 3), dtype),
    )


def no_device_work(*args, **kwargs):
    pytest.fail("This request must finish before device setup or density evaluation.")


@pytest.mark.parametrize("count, draws", [(2, 0), (0, 0), (0, 5)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_empty_request_returns_host_arrays_without_device_work(
    monkeypatch, count, draws, dtype
):
    monkeypatch.setattr(nuts, "_prepare_data", no_device_work)
    monkeypatch.setattr(nuts, "_compiled", no_device_work)
    result = sample(no_device_work, jobs(count, dtype), draws, data=object())
    assert result.position.shape == (count, draws, 3)
    for name in ("position", "logdensity", "acceptance_rate"):
        value = getattr(result, name)
        assert isinstance(value, np.ndarray)
        assert value.dtype == dtype
    for name in ("num_integration_steps", "is_divergent", "is_turning"):
        value = getattr(result, name)
        assert isinstance(value, np.ndarray)
        assert value.shape == (count, draws)
        assert value.dtype == (np.int32 if name == "num_integration_steps" else bool)
    assert result.logdensity.shape == result.acceptance_rate.shape == (count, draws)
    assert result.num_iterations == result.num_evaluations == 0


@pytest.mark.parametrize("draws", [-1, 2**31])
def test_invalid_draw_count_is_rejected_before_output_allocation(monkeypatch, draws):
    initial = jobs()
    monkeypatch.setattr(nuts.np, "empty", no_device_work)
    monkeypatch.setattr(nuts, "_prepare_data", no_device_work)
    with pytest.raises(ValueError, match="num_draws"):
        sample(no_device_work, initial, draws)


@pytest.mark.parametrize(
    "options, parameter",
    [
        ({"num_lanes": 0}, "num_lanes"),
        ({"num_lanes": -1}, "num_lanes"),
        ({"max_depth": 0}, "max_depth"),
        ({"max_depth": 31}, "max_depth"),
    ],
)
def test_unsafe_lane_and_depth_limits_are_rejected(monkeypatch, options, parameter):
    monkeypatch.setattr(nuts, "_prepare_data", no_device_work)
    monkeypatch.setattr(nuts, "_compiled", no_device_work)
    with pytest.raises(ValueError, match=parameter):
        sample(no_device_work, jobs(), 1, **options)


@pytest.mark.parametrize(
    "draws, options",
    [(1.5, {}), (1, {"num_lanes": 1.5}), (1, {"max_depth": 1.5})],
)
def test_counts_must_be_integers(monkeypatch, draws, options):
    monkeypatch.setattr(nuts, "_prepare_data", no_device_work)
    with pytest.raises(TypeError):
        sample(no_device_work, jobs(), draws, **options)


@pytest.mark.parametrize("depth, lanes", [(1, 1), (10, 2), (30, 4)])
def test_valid_positive_requests_reach_the_existing_kernel(monkeypatch, depth, lanes):
    class ReachedKernel(Exception):
        pass

    def compiled(logdensity, max_depth):
        assert max_depth == depth
        raise ReachedKernel

    monkeypatch.setattr(nuts, "_compiled", compiled)
    with pytest.raises(ReachedKernel):
        sample(
            no_device_work,
            jobs(),
            np.int64(1),
            num_lanes=np.int64(lanes),
            max_depth=np.int64(depth),
        )


ENTRY_POINTS = {
    "sample": lambda density, jobs: sample(density, jobs, 1),
    "sample, no draws": lambda density, jobs: sample(density, jobs, 0),
    "sample_batches": lambda density, jobs: next(
        sample_batches(density, jobs, max_rounds=1)
    ),
    "sample_batches, no rounds": lambda density, jobs: next(
        sample_batches(density, jobs, max_rounds=0), None
    ),
    "sample_batches, pooled warmup": lambda density, jobs: next(
        sample_batches(density, jobs, schedule=PooledStreaming(), max_rounds=1)
    ),
    "sample_batches, windowed warmup": lambda density, jobs: next(
        sample_batches(density, jobs, schedule=FixedWindows((3,), 2), max_rounds=1)
    ),
    "lower_sample_batches": lambda density, jobs: lower_sample_batches(
        density, jobs, max_rounds=1
    ),
    "warmup": lambda density, jobs: warmup(density, jobs),
}

BAD_STEPS = {
    "zero": np.array([0.5, 0.0]),
    "negative": np.array([0.5, -0.5]),
    "infinite": np.array([np.inf, 0.5]),
    "nan": np.array([0.5, np.nan]),
    "scalar": np.array(0.5),
    "column": np.full((2, 1), 0.5),
    "one too many": np.full(3, 0.5),
}


@pytest.mark.parametrize("run", ENTRY_POINTS.values(), ids=ENTRY_POINTS.keys())
@pytest.mark.parametrize("step", BAD_STEPS.values(), ids=BAD_STEPS.keys())
def test_every_sampler_refuses_a_step_size_that_cannot_move_a_chain(monkeypatch, run, step):
    # A zero step returns the starting position with acceptance one and no divergence.
    monkeypatch.setattr(nuts, "_prepare_data", no_device_work)
    monkeypatch.setattr(nuts, "_compiled", no_device_work)
    message = r"jobs\.step_size must have shape \(2,\) and finite positive entries"
    with pytest.raises(ValueError, match=message):
        run(no_device_work, jobs()._replace(step_size=step))


@pytest.mark.parametrize("run", ENTRY_POINTS.values(), ids=ENTRY_POINTS.keys())
def test_a_step_size_that_rounds_to_zero_in_the_position_dtype_is_refused(monkeypatch, run):
    monkeypatch.setattr(nuts, "_prepare_data", no_device_work)
    monkeypatch.setattr(nuts, "_compiled", no_device_work)
    single = jobs(dtype=np.float32)._replace(step_size=np.array([0.5, 1e-50]))
    with pytest.raises(ValueError, match=r"jobs\.step_size"):
        run(no_device_work, single)


def test_the_smallest_positive_step_sizes_still_reach_the_kernel(monkeypatch):
    class ReachedKernel(Exception):
        pass

    def compiled(logdensity, max_depth):
        raise ReachedKernel

    monkeypatch.setattr(nuts, "_compiled", compiled)
    tiny = np.array([1e-250, np.nextafter(0.0, 1.0)])
    with pytest.raises(ReachedKernel):
        sample(no_device_work, jobs()._replace(step_size=tiny), 1)
