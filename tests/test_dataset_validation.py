"""An invalid dataset index must never silently select a different target."""

import numpy as np
import pytest

from batched_nuts import Jobs, lower_sample_batches, sample, sample_batches, warmup
from batched_nuts.nuts import _prepare_data, _prepare_queue


def jobs(indices):
    return Jobs(
        np.zeros((1, 2), np.uint32),
        np.zeros((1, 2)),
        np.ones(1),
        np.ones((1, 2)),
        dataset=indices,
    )


def density(*args):
    pytest.fail("Index validation must not evaluate the density.")


@pytest.mark.parametrize("entry", [sample, sample_batches, lower_sample_batches, warmup])
@pytest.mark.parametrize(
    "indices, error, message",
    [
        (np.array([2]), ValueError, "in bounds"),
        (np.array([-3]), ValueError, "in bounds"),
        (np.array([0.9]), TypeError, "integer"),
        (np.array([2**32]), ValueError, "int32"),
        (np.array([2**64 - 1], np.uint64), ValueError, "int32"),
        (np.array([0, 1]), ValueError, "one index per job"),
        (np.array(0), ValueError, "one index per job"),
    ],
)
def test_invalid_indices_fail_before_sampling(entry, indices, error, message):
    data = np.array([10.0, 20.0])
    with pytest.raises(error, match=message):
        if entry is sample:
            entry(density, jobs(indices), 0, data=data)
        elif entry is warmup:
            entry(density, jobs(indices), data=data)
        else:
            result = entry(density, jobs(indices), data=data, max_rounds=0)
            if entry is sample_batches:
                list(result)


@pytest.mark.parametrize("index", [-2, -1, 0, 1])
def test_valid_indices_select_the_requested_shared_row_without_mutating_inputs(index):
    indices = np.array([index], np.int64)
    data = {"x": np.array([10.0, 20.0]), "y": np.array([[1.0], [2.0]])}
    original = {key: value.copy() for key, value in data.items()}
    _, queue = _prepare_queue(density, jobs(indices), data)
    indexed, shared = _prepare_data(data, queue, lower=True)
    assert indexed is None
    assert queue.dataset.dtype == np.int32
    for key in data:
        np.testing.assert_array_equal(shared[key], original[key][index])
        np.testing.assert_array_equal(data[key], original[key])
    np.testing.assert_array_equal(indices, [index])


@pytest.mark.parametrize(
    "data, message",
    [
        ({"x": np.ones(2), "y": np.ones(1)}, "in bounds"),
        ({"x": np.ones(2), "y": np.array(1.0)}, "leading dataset axis"),
        (np.empty(0), "in bounds"),
    ],
)
def test_every_indexed_leaf_must_supply_the_requested_row(data, message):
    with pytest.raises(ValueError, match=message):
        _prepare_queue(density, jobs(np.array([1])), data)


def test_omitted_indices_still_share_scalar_data():
    data = np.array(4.0)
    _, queue = _prepare_queue(density, jobs(None), data)
    indexed, shared = _prepare_data(data, queue, lower=True)
    assert queue.dataset is indexed is None
    assert shared is data


def test_distinct_valid_indices_still_use_indexed_data():
    initial = jobs(np.array([0, -1]))
    initial = initial._replace(
        key=np.zeros((2, 2), np.uint32),
        position=np.zeros((2, 2)),
        step_size=np.ones(2),
        inverse_mass=np.ones((2, 2)),
    )
    data = np.array([10.0, 20.0])
    _, queue = _prepare_queue(density, initial, data)
    indexed, shared = _prepare_data(data, queue, lower=True)
    assert indexed is data
    assert shared is None
    np.testing.assert_array_equal(queue.dataset, [0, -1])
