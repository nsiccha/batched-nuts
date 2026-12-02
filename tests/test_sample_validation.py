"""Fixed-count sampling must validate its budget before starting device work."""

import numpy as np
import pytest

from batched_nuts import Jobs, nuts, sample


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
