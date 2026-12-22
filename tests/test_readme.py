"""The README's examples run and do what the README says."""

import re
from pathlib import Path

import numpy as np

from batched_nuts import Branch
from batched_nuts.branching import Parent

README = (Path(__file__).parent.parent / "README.md").read_text()


def test_usage_example():
    example = re.search(r"```python\n(.*?)```", README, re.DOTALL).group(1)
    names = {}
    exec(example, names)
    draws = names["draws"]
    assert draws.position.shape == (200, 250, 4)
    assert isinstance(draws.position, np.ndarray)
    # every chain samples its own target: a normal distribution around its dataset's mean
    means = np.asarray(names["data"]["mean"])[np.asarray(names["jobs"].dataset)]
    error = draws.position.mean(axis=1) - means
    assert np.abs(error).max() < 1.0
    assert np.abs(error.mean(axis=0)).max() < 0.05

    checked = re.search(
        r"```python\n(def evaluate\(position, data\).*?)```", README, re.DOTALL
    )
    exec(checked.group(1), names)
    np.testing.assert_array_equal(names["draws"].position, draws.position[:, :10])


def test_warmup_endpoint_example_skips_a_parent_without_one():
    pattern = r"```python\n(def choose_warmup_endpoints.*?)```"
    names = {"Branch": Branch}
    exec(re.search(pattern, README, re.DOTALL).group(1), names)
    parents = (Parent(0, 0, None, ()), Parent(1, 0, None, (3, 9)), Parent(2, 0, 12, (4,)))
    choose = names["choose_warmup_endpoints"]
    assert choose(None, parents, 2) == [Branch(1, 9, 20), Branch(2, 4, 20)]
    assert choose(None, parents, 1) == [Branch(1, 9, 20)]
    assert choose(None, parents[:1], 2) == []
