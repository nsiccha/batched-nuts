"""NUTS for many chains at once, batched by gradient evaluation.

The chains run side by side in the *lanes* of one `jax.vmap`.  Every iteration of the
batched loop evaluates the gradient exactly once per lane: one leapfrog step.  What that
step means differs from lane to lane.  It may extend a trajectory, end a subtree or end a
transition, in which case the lane records its draw and begins the next transition in the
following iteration.  No lane ever waits for another.  A lane whose chain has all its
draws is handed the next chain from a queue.

The transition is the NUTS of Stan and `blackjax.nuts`: multinomial sampling, biased
progressive sampling between subtrees, uniform progressive sampling within a subtree, and
a divergence when the energy error exceeds 1000. Its U-turn criterion is Stan's by
default (`uturn="stan"`): generalized U-turn checks of every balanced block of a subtree
and of the whole trajectory after each doubling, each also across its middle. With
`uturn="numpyro"` it is the criterion of NumPyro and `blackjax.nuts`, and since the
random numbers are derived from the key of a transition in the same way and the leapfrog
arithmetic is written in the same order, the same key then gives the same trajectory and
the same draw as `blackjax.nuts` (up to how the compiler rounds the arithmetic of the log
density itself).
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache, partial
from operator import index
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from batched_nuts.metric import (
    MetricFactor,
    _kinetic_energy,
    _momentum,
    _validate_factor,
    _velocity,
)

DIVERGENCE_THRESHOLD = 1000
# Folded into a transition's key to draw its step-size factor; distinct from the
# PooledStreaming warmup jitter's tag, so the two never share a random number.
_STEP_JITTER_TAG = 0x51E7


@dataclass(frozen=True)
class CheckedDensity:
    """Supply one JAX evaluation returning (scalar value, gradient, scalar int32 code).

    The arguments are the same as for a scalar log density. A positive code raises
    DensityCheckError at the next host boundary, even for a rejected proposal.
    """

    evaluate: Callable


class _Failure(NamedTuple):
    job: int
    code: int
    phase: str
    round: int


class DensityCheckError(RuntimeError):
    """The first positive check for each affected job is in `failures`."""

    def __init__(self, failures):
        self.failures = tuple(failures)
        super().__init__(self.failures)

    def __str__(self):
        details = ", ".join(
            f"job {f.job} (code {f.code}, {f.phase} round {f.round})" for f in self.failures
        )
        return f"Density check failed for {details}."


def _evaluate(target, position, *args):
    if not isinstance(target, CheckedDensity):
        value, grad = jax.value_and_grad(target)(position, *args)
        return value, grad, None
    value, grad, code = target.evaluate(position, *args)
    if jnp.shape(value) != () or jnp.shape(grad) != position.shape:
        raise ValueError(
            "CheckedDensity requires a scalar value and a position-shaped gradient."
        )
    code = jnp.asarray(code)
    if code.shape != () or code.dtype != jnp.int32:
        raise TypeError("CheckedDensity requires a scalar int32 code.")
    return value, grad, code


class _Check(NamedTuple):
    """Keep the first failure independently of the trajectory and its proposal."""

    code: Any
    round: Any
    sampling: Any

    def advance(self, code, active, sampling):
        track = active & (self.code <= 0)
        return _Check(
            jnp.where(track, code, self.code),
            self.round + track,
            jnp.where(track, sampling, self.sampling),
        )


def _raise_if_failed(lanes, chains, *, start=False, elapsed=0):
    check = lanes.check
    if check is None:
        return
    codes = np.asarray(check.code)
    failed = np.flatnonzero(codes > 0)
    if failed.size:
        jobs, steps, sampling = jax.device_get((chains.job, check.round, check.sampling))
        raise DensityCheckError(
            _Failure(
                int(jobs[i]),
                int(codes[i]),
                "initial" if start else "sampling" if sampling[i] else "warmup",
                elapsed + int(steps[i]),
            )
            for i in failed
        )


class Jobs(NamedTuple):
    """The chains to run, one row per chain."""

    key: Any  # (num_jobs,) PRNG keys; transition t of a chain uses `fold_in(key, t)`
    position: Any  # (num_jobs, dim) initial positions
    step_size: Any  # (num_jobs,)
    inverse_mass: Any  # (num_jobs, dim) diagonal inverse mass, or MetricFactor
    dataset: Any = None  # row per chain in a data table; omit to share the entire input
    # (num_jobs, ...) a chart per chain, passed to the density: `logdensity(position,
    # chart)`, or `logdensity(position, chart, data)` with data; omit for neither
    chart: Any = None


class Draws(NamedTuple):
    """The result of `sample`.  Arrays have the leading axes (num_jobs, num_draws)."""

    position: np.ndarray
    logdensity: np.ndarray
    num_integration_steps: np.ndarray
    is_divergent: np.ndarray
    is_turning: np.ndarray
    acceptance_rate: np.ndarray
    num_iterations: int  # iterations of the batched loop, one gradient per lane each
    num_evaluations: int  # those of the gradients that advanced a chain


class Chain(NamedTuple):
    """What a lane is running.  Constant while the batched loop runs."""

    job: Any  # row of the chain in `Jobs`
    key: Any
    step_size: Any
    inverse_mass: Any
    data: Any  # the chain's slice of the data
    chart: Any = None  # the chain's chart (see `Jobs.chart`)
    # The half-width j of the uniform factor in [1 - j, 1 + j] that multiplies the
    # step size of each sampling transition; None (the default) for no jitter.
    step_jitter: Any = None
    # True: Stan's U-turn criterion (see `_advance`). None: that of `blackjax.nuts`.
    uturn_stan: Any = None


class Point(NamedTuple):
    """One end of a trajectory."""

    position: Any
    momentum: Any
    grad: Any


class Proposal(NamedTuple):
    """A candidate for the next draw, chosen among the states of (part of) a trajectory."""

    position: Any
    logdensity: Any
    grad: Any
    weight: Any  # log of the sum of exp(initial energy - energy) over those states
    sum_log_accept: Any  # log of the sum of min(1, exp(initial energy - energy))


class Lane(NamedTuple):
    """Where a lane is in its chain: what it carries from one iteration to the next."""

    # Whether the lane has a chain to run.  One without keeps running its last chain,
    # which keeps its values valid, but records nothing.
    active: Any
    draw: Any  # index of the current transition = number of draws recorded so far
    # The state of the chain.  During a transition it doubles as the proposal chosen
    # among the trajectory built so far, which starts out as the state of the chain.
    proposal: Proposal
    # The current transition.
    tree_key: Any
    energy: Any  # of the initial state
    depth: Any  # number of completed doublings; the current subtree has 2**depth leaves
    direction: Any  # +1 or -1: the end of the trajectory the current subtree extends
    left: Point
    right: Point
    momentum_sum: Any  # over the trajectory, without the current subtree
    num_steps: Any  # leapfrog steps of the trajectory, without the current subtree
    # The current subtree.
    leaf_keys: Any  # leaf number i of the subtree uses `fold_in(leaf_keys, i)`
    accept_key: Any  # decides whether the subtree's proposal replaces the trajectory's
    leaf: Any  # index of the next leaf
    sub: Proposal
    sub_momentum_sum: Any
    checkpoint_momentum: Any  # (rows, dim), see `_checkpoint_rows`
    checkpoint_sum: Any  # (rows, dim)
    # With Stan's criterion, (rows, dim): the momentum of the leaf before each stored one
    # (for leaf 0, the end of the trajectory the subtree extends).
    checkpoint_previous: Any = None
    # With Stan's criterion, (rows,): whether the block in the row above, up to and
    # including the stored leaf, makes a U-turn (row 0 has none above and is not used).
    checkpoint_turning: Any = None
    check: _Check | None = None


class Record(NamedTuple):
    """A finished transition."""

    job: Any
    draw: Any
    position: Any
    logdensity: Any
    num_integration_steps: Any
    is_divergent: Any
    is_turning: Any
    acceptance_rate: Any
    chart: Any = None  # the chart of the position, when the jobs have charts


class State(NamedTuple):
    """The carry of the batched loop."""

    lanes: Lane  # every field with a leading axis (num_lanes,)
    records: Record  # every field with a leading axis (buffer_size,)
    num_records: Any  # rows of `records` that are filled
    num_iterations: Any  # since the loop was entered
    num_evaluations: Any  # since the loop was entered


def _where(condition, a, b):
    return jax.tree.map(lambda x, y: jnp.where(condition, x, y), a, b)


def _end_products(inverse_mass, momentum_left, momentum_right, momentum_sum, stan):
    """Per coordinate, the velocity at each end of a stretch times its summed momentum.

    `momentum_sum` includes both ends. Stan compares the end velocities with that sum;
    `blackjax.nuts` (from NumPyro) with the sum less half of each end (`stan` None).
    """
    rho = momentum_sum
    if stan is None:
        rho = momentum_sum - (momentum_right + momentum_left) / 2
    return tuple(
        _velocity(inverse_mass, end) * rho for end in (momentum_left, momentum_right)
    )


def _is_turning(inverse_mass, momentum_left, momentum_right, momentum_sum, stan=None):
    """The generalized U-turn criterion for a stretch of trajectory."""
    left, right = _end_products(
        inverse_mass, momentum_left, momentum_right, momentum_sum, stan
    )
    return (jnp.sum(left, axis=-1) <= 0) | (jnp.sum(right, axis=-1) <= 0)


def _are_turning(inverse_mass, stacks, stan):
    """`_is_turning` for every row of several equally long stacks of stretches.

    One reduction makes all the sums, in a single pass over the checkpoint tables. With
    one reduction per sum, a GPU writes the momentum sums that they share to memory first.
    """
    products = [x for stack in stacks for x in _end_products(inverse_mass, *stack, stan)]
    zero = jnp.zeros((), products[0].dtype)
    sums = jax.lax.reduce(
        tuple(products),
        (zero,) * len(products),
        lambda x, y: tuple(a + b for a, b in zip(x, y, strict=True)),
        (products[0].ndim - 1,),
    )
    ends = [x <= 0 for x in sums]
    return [left | right for left, right in zip(ends[::2], ends[1::2], strict=True)]


def _checkpoint_rows(leaf):
    """Rows of the checkpoint table to compare with after leaf number `leaf`.

    A subtree is checked for U-turns block by block: every balanced block of 2, 4, 8, ...
    consecutive leaves must not turn.  The blocks that end at an odd leaf start at even
    leaves, and few of those have to be remembered: an even leaf stores its momentum and
    the momentum sum up to it in row `last` (the number of blocks still open before it),
    and an odd leaf closes the blocks stored in rows `first..last`. An even leaf closes no
    block (`first > last`). A subtree has at most 2**(max_depth - 1) leaves, so
    max_depth - 1 rows are enough (one if max_depth is 1).
    """
    last = jax.lax.population_count(leaf >> 1)
    num_closing = jax.lax.population_count((~leaf & (leaf + 1)) - 1)
    return last - num_closing + 1, last


def _begin_transition(chain: Chain, lane: Lane) -> Lane:
    """Draw a momentum and start a trajectory at the state of the chain."""
    state = lane.proposal
    dtype = state.position.dtype
    momentum_key, tree_key = jax.random.split(jax.random.fold_in(chain.key, lane.draw), 2)
    noise = jax.random.normal(momentum_key, state.position.shape, dtype)
    momentum = _momentum(chain.inverse_mass, noise)
    end = Point(state.position, momentum, state.grad)
    return lane._replace(
        proposal=state._replace(
            weight=jnp.zeros((), dtype), sum_log_accept=jnp.full((), -jnp.inf, dtype)
        ),
        tree_key=tree_key,
        energy=-state.logdensity + _kinetic_energy(chain.inverse_mass, momentum),
        depth=jnp.int32(0),
        left=end,
        right=end,
        momentum_sum=momentum,
        num_steps=jnp.int32(0),
    )


def _begin_doubling(lane: Lane) -> Lane:
    """Start a subtree: choose the end of the trajectory it extends, derive its keys."""
    keys = jax.random.split(jax.random.fold_in(lane.tree_key, lane.depth), 3)
    direction = jnp.where(jax.random.bernoulli(keys[0]), 1, -1).astype(jnp.int32)
    return lane._replace(
        direction=direction, leaf_keys=keys[1], accept_key=keys[2], leaf=jnp.int32(0)
    )


def _begin(chain: Chain, lane: Lane) -> Lane:
    """Begin a chain's first transition, and its first subtree, at the lane's state."""
    return _begin_doubling(_begin_transition(chain, lane))


def _transition_step(chain: Chain, lane: Lane):
    """The step size of the lane's current transition.

    With a step jitter j, the chain's step size times a factor uniform in [1 - j, 1 + j].
    The factor is drawn from the transition's key folded with its own tag, so every
    leapfrog step of a trajectory uses the same factor, the momentum and tree keys stay
    those of `blackjax.nuts`, and the draws do not depend on the lane that runs them.
    """
    if chain.step_jitter is None:
        return chain.step_size
    key = jax.random.fold_in(jax.random.fold_in(chain.key, lane.draw), _STEP_JITTER_TAG)
    dtype = jnp.result_type(chain.step_size)
    factor = jax.random.uniform(key, (), dtype, -1.0, 1.0)
    return chain.step_size * (1 + chain.step_jitter * factor)


def _check_uturn(uturn):
    """The `Chain.uturn_stan` of a `uturn` argument: True for "stan", None for "numpyro"."""
    if uturn not in ("stan", "numpyro"):
        raise ValueError('uturn must be "stan" or "numpyro".')
    return True if uturn == "stan" else None


def _check_max_depth(max_depth):
    """The largest number of doublings as an int: 1 to 30, so step counts fit in int32."""
    max_depth = index(max_depth)
    if not 1 <= max_depth <= 30:
        raise ValueError("max_depth must be between 1 and 30.")
    return max_depth


def _check_step_jitter(step_jitter):
    """None for no jitter, else the validated half-width (0 <= j < 1)."""
    if isinstance(step_jitter, bool) or not np.isscalar(step_jitter):
        raise TypeError("step_jitter must be a real number.")
    if not (np.isfinite(step_jitter) and 0 <= step_jitter < 1):
        raise ValueError("step_jitter must lie in [0, 1).")
    return None if step_jitter == 0 else float(step_jitter)


def _advance(
    logdensity, max_depth, chain: Chain, lane: Lane, *, warmup_info=False, sampling=True
):
    """Take a leapfrog step, exposing the two proposal probabilities for warmup."""
    inverse_mass = chain.inverse_mass

    # One leapfrog step from the end of the trajectory that the current subtree extends.
    forward = lane.direction > 0
    start = _where(forward, lane.right, lane.left)
    step_size = lane.direction * _transition_step(chain, lane)
    momentum = start.momentum + step_size * 0.5 * start.grad
    position = start.position + step_size * _velocity(inverse_mass, momentum)
    logp, grad, code = _evaluate(logdensity, position, *_density_inputs(chain))
    if code is not None:
        lane = lane._replace(check=lane.check.advance(code, lane.active, sampling))
    momentum = momentum + step_size * 0.5 * grad
    end = Point(position, momentum, grad)

    # The new state as a proposal of its own.
    delta = lane.energy - (-logp + _kinetic_energy(inverse_mass, momentum))
    delta = jnp.where(jnp.isnan(delta), -jnp.inf, delta)
    leaf = Proposal(position, logp, grad, delta, jnp.minimum(delta, 0.0))
    diverging = -delta > DIVERGENCE_THRESHOLD

    # Within the subtree every state is equally entitled to be the proposal (uniform
    # progressive sampling): the new one replaces the old one with probability
    # weight / (weight of all states of the subtree so far).
    first = lane.leaf == 0
    old = lane.sub
    leaf_probability = jax.scipy.special.expit(leaf.weight - old.weight)
    accept = first | jax.random.bernoulli(
        jax.random.fold_in(lane.leaf_keys, lane.leaf), leaf_probability
    )
    sub = _where(accept, leaf, old)._replace(
        weight=jnp.where(first, leaf.weight, jnp.logaddexp(old.weight, leaf.weight)),
        sum_log_accept=jnp.where(
            first,
            leaf.sum_log_accept,
            jnp.logaddexp(old.sum_log_accept, leaf.sum_log_accept),
        ),
    )
    sub_momentum_sum = jnp.where(first, momentum, lane.sub_momentum_sum + momentum)

    # Does a balanced block of the subtree that ends at this leaf make a U-turn?
    first_row, last_row = _checkpoint_rows(lane.leaf)
    even = lane.leaf % 2 == 0

    def store(table, value):
        return table.at[last_row].set(jnp.where(even, value, table[last_row]))

    checkpoint_momentum = store(lane.checkpoint_momentum, momentum)
    checkpoint_sum = store(lane.checkpoint_sum, sub_momentum_sum)
    checkpoint_previous = lane.checkpoint_previous
    checkpoint_turning = lane.checkpoint_turning
    stan = chain.uturn_stan
    block_sum = sub_momentum_sum - checkpoint_sum + checkpoint_momentum
    stacks = [(checkpoint_momentum, momentum, block_sum)]
    if stan is not None:
        # Stan also checks each closing block of four or more leaves across the middle:
        # its left half with the first leaf of its right half, and its right half with
        # the last leaf of its left half. The right half of the block in row r is the
        # block in row r + 1, so both checks belong to the row of the right half.
        checkpoint_previous = store(checkpoint_previous, start.momentum)
        right_extended = block_sum + checkpoint_previous
        stacks.append((checkpoint_previous, momentum, right_extended))
    block_turning, *right_turning = _are_turning(inverse_mass, stacks, stan)
    rows = jnp.arange(len(checkpoint_sum))
    closing = (first_row <= rows) & (rows <= last_row)
    sub_turning = jnp.any(block_turning & closing)
    if stan is not None:
        # The check of the left half is known when the right half starts, at the leaf
        # stored in its row: it is made once there, for one row, and remembered.
        above = jnp.maximum(last_row - 1, 0)
        left_momentum = checkpoint_momentum[above]
        left_extended = sub_momentum_sum - checkpoint_sum[above] + left_momentum
        checkpoint_turning = store(
            checkpoint_turning,
            _is_turning(inverse_mass, left_momentum, momentum, left_extended, stan),
        )
        across = checkpoint_turning | right_turning[0]
        sub_turning |= jnp.any(across & closing & (rows > first_row))

    num_leaves = lane.leaf + 1
    sub_done = (num_leaves == 1 << lane.depth) | sub_turning | diverging
    left = _where(forward, lane.left, end)
    right = _where(forward, end, lane.right)

    # At the end of a subtree: merge it into the trajectory.  A complete subtree hands
    # over its proposal with probability min(1, its weight / weight of the trajectory)
    # (biased progressive sampling); one that stopped early is not sampled from.
    top = lane.proposal
    complete = ~(sub_turning | diverging)
    subtree_probability = jnp.clip(jnp.exp(sub.weight - top.weight), max=1)
    take = complete & jax.random.bernoulli(lane.accept_key, subtree_probability)
    merged = _where(take, sub, top)._replace(
        weight=jnp.where(complete, jnp.logaddexp(top.weight, sub.weight), top.weight),
        sum_log_accept=jnp.logaddexp(top.sum_log_accept, sub.sum_log_accept),
    )
    momentum_sum = lane.momentum_sum + sub_momentum_sum
    num_steps = lane.num_steps + num_leaves
    turning = sub_turning | _is_turning(
        inverse_mass, left.momentum, right.momentum, momentum_sum, stan
    )
    if stan is not None:
        # The same two checks across the middle of the whole trajectory: the old part
        # with the subtree's first leaf, and the subtree with the old part's near end.
        far = _where(forward, lane.left, lane.right).momentum
        first_leaf, near = checkpoint_momentum[0], checkpoint_previous[0]
        across = _is_turning(
            inverse_mass, far, first_leaf, lane.momentum_sum + first_leaf, stan
        ) | _is_turning(inverse_mass, near, momentum, sub_momentum_sum + near, stan)
        turning = turning | across
    depth = lane.depth + 1
    ended = sub_done & (diverging | turning | (depth == max_depth))

    record = Record(
        job=chain.job,
        draw=lane.draw,
        position=merged.position,
        logdensity=merged.logdensity,
        num_integration_steps=num_steps,
        is_divergent=diverging,
        is_turning=turning,
        acceptance_rate=jnp.exp(merged.sum_log_accept) / num_steps,
        chart=chain.chart,
    )
    done = lane.active & ended

    lane = lane._replace(
        draw=lane.draw + done,
        proposal=_where(sub_done, merged, top),
        depth=jnp.where(sub_done, depth, lane.depth),
        left=left,
        right=right,
        momentum_sum=jnp.where(sub_done, momentum_sum, lane.momentum_sum),
        num_steps=jnp.where(sub_done, num_steps, lane.num_steps),
        leaf=num_leaves,
        sub=sub,
        sub_momentum_sum=sub_momentum_sum,
        checkpoint_momentum=checkpoint_momentum,
        checkpoint_sum=checkpoint_sum,
        checkpoint_previous=checkpoint_previous,
        checkpoint_turning=checkpoint_turning,
    )
    probabilities = (
        jnp.where(first, 1.0, leaf_probability),
        jnp.where(sub_done & complete, subtree_probability, 0.0),
    )
    result = lane, record, ended, sub_done, end, probabilities
    return (*result, delta, accept, sub_done & take) if warmup_info else result


def _begin_next(chain, lane, ended, sub_done):
    lane = _where(ended, _begin_transition(chain, lane), lane)
    return _where(sub_done, _begin_doubling(lane), lane)


def _step(logdensity, max_depth, chain, lane):
    lane, record, ended, sub_done, _, _ = _advance(logdensity, max_depth, chain, lane)
    return _begin_next(chain, lane, ended, sub_done), record, lane.active & ended


def _write_records(state, records, done):
    buffer_size = state.records.job.shape[0]
    row = state.num_records + jnp.cumsum(done, dtype=jnp.int32) - 1
    row = jnp.where(done, row, buffer_size)  # out of range: not written
    return jax.tree.map(
        lambda buffer, new: buffer.at[row].set(new, mode="drop"), state.records, records
    )


def _iteration(logdensity, max_depth, chains: Chain, num_draws, state: State) -> State:
    """One gradient evaluation in every lane; collect the transitions that finished."""
    count = partial(jnp.sum, dtype=jnp.int32)
    num_evaluations = state.num_evaluations + count(state.lanes.active)
    lanes, records, done = jax.vmap(partial(_step, logdensity, max_depth))(
        chains, state.lanes
    )
    records = _write_records(state, records, done)
    finished = jnp.bool_(False) if num_draws is None else done & (lanes.draw == num_draws)
    return State(
        lanes=lanes._replace(active=lanes.active & ~finished),
        records=records,
        num_records=state.num_records + count(done),
        num_iterations=state.num_iterations + 1,
        num_evaluations=num_evaluations,
    )


def _start_rounds(state):
    # Report rounds relative to this call. The host adds its unbounded stream clock.
    check = state.lanes.check
    if check is not None:
        check = check._replace(round=jnp.zeros_like(check.round))
        state = state._replace(lanes=state.lanes._replace(check=check))
    return state._replace(num_iterations=jnp.int32(0))


def _loop(
    logdensity,
    max_depth,
    state: State,
    chains: Chain,
    shared_data,
    num_draws,
    chains_waiting,
    max_rounds=None,
    first_draw=False,
):
    """Iterate until the host has something to do.

    That is: all chains are done, or a lane is idle while chains are waiting, or the
    record buffer has no room for another iteration.
    """
    num_lanes = state.lanes.active.shape[0]
    buffer_size = state.records.job.shape[0]
    state = _start_rounds(state)._replace(num_evaluations=jnp.int32(0))

    def go_on(state):
        active = state.lanes.active
        room = state.num_records + num_lanes <= buffer_size
        budget = True if max_rounds is None else state.num_iterations < max_rounds
        emit = ~jnp.asarray(first_draw) | (state.num_records == 0)
        return emit & budget & room & jnp.any(active) & ~(chains_waiting & jnp.any(~active))

    target = _bind_shared_data(logdensity, shared_data)
    iteration = partial(_iteration, target, max_depth, chains, num_draws)
    return jax.lax.while_loop(go_on, iteration, state)


def _assign(logdensity, lanes: Lane, chains: Chain, take, job, jobs: Jobs, data):
    """Hand the chains in the rows of `jobs` to the lanes marked in `take`.

    `take`, `job` and `jobs` have one row per lane; the rows of lanes that take nothing
    are ignored.  The new chains start at their initial positions, which are evaluated
    here, and begin their first transition.
    """

    def choose(new, old):
        return jnp.where(take.reshape((-1,) + (1,) * (old.ndim - 1)), new, old)

    chains = Chain(
        job=choose(job, chains.job),
        key=choose(jax.random.wrap_key_data(jobs.key), chains.key),
        step_size=choose(jobs.step_size, chains.step_size),
        inverse_mass=jax.tree.map(choose, jobs.inverse_mass, chains.inverse_mass),
        data=jax.tree.map(
            lambda table, old: choose(table[jobs.dataset], old), data, chains.data
        ),
        chart=None if jobs.chart is None else choose(jobs.chart, chains.chart),
        step_jitter=chains.step_jitter,  # settings of the run, the same in every lane
        uturn_stan=chains.uturn_stan,
    )
    taken = _start_lanes(logdensity, lanes, chains, jobs.position)
    return jax.vmap(_where)(take, taken, lanes), chains


def _start_lanes(logdensity, lanes, chains, position):
    logp, grad, code = jax.vmap(partial(_evaluate, logdensity))(
        position, *_density_inputs(chains)
    )
    taken = lanes._replace(
        active=jnp.ones_like(lanes.active),
        draw=jnp.zeros_like(lanes.draw),
        proposal=lanes.proposal._replace(position=position, logdensity=logp, grad=grad),
        check=None
        if code is None
        else _Check(code, jnp.zeros_like(code), jnp.zeros_like(code, bool)),
    )
    return jax.vmap(_begin)(chains, taken)


def _refill(logdensity, state, chains, take, job, jobs, data, shared_data):
    logdensity = _bind_shared_data(logdensity, shared_data)
    lanes, chains = _assign(logdensity, state.lanes, chains, take, job, jobs, data)
    return state._replace(lanes=lanes), chains


@lru_cache(maxsize=16)
def _compiled(logdensity: Callable | CheckedDensity, max_depth: int):
    refill = jax.jit(partial(_refill, logdensity), donate_argnums=(0, 1))
    loop = jax.jit(partial(_loop, logdensity, max_depth), donate_argnums=0)
    return refill, loop


def _empty_lanes(
    num_lanes,
    dim,
    dtype,
    max_depth,
    data,
    metric=None,
    chart=None,
    step_jitter=None,
    uturn_stan=True,
    checked=False,
):
    """Lanes without chains (`chart`: the jobs' charts, whose row shape the lanes take;
    `step_jitter`: None, or the run's sampling step jitter, see `_transition_step`;
    `uturn_stan`: True for Stan's U-turn criterion, None for that of `blackjax.nuts`)."""
    scalar, vector = jnp.zeros((), dtype), jnp.zeros(dim, dtype)
    table = jnp.zeros((max(max_depth - 1, 1), dim), dtype)
    index = jnp.int32(0)
    key = jax.random.key(0)
    end = Point(vector, vector, vector)
    proposal = Proposal(vector, scalar, vector, scalar, scalar)
    lane = Lane(
        active=False,
        draw=index,
        proposal=proposal,
        tree_key=key,
        energy=scalar,
        depth=index,
        direction=index,
        left=end,
        right=end,
        momentum_sum=vector,
        num_steps=index,
        leaf_keys=key,
        accept_key=key,
        leaf=index,
        sub=proposal,
        sub_momentum_sum=vector,
        checkpoint_momentum=table,
        checkpoint_sum=table,
        checkpoint_previous=None if uturn_stan is None else table,
        checkpoint_turning=None if uturn_stan is None else jnp.zeros(len(table), bool),
        check=_Check(index, index, False) if checked else None,
    )
    initial_metric = (
        jax.tree.map(lambda x: jnp.asarray(x[0]), metric)
        if isinstance(metric, MetricFactor)
        else vector
    )
    row = None if chart is None else jnp.zeros(jnp.shape(chart)[1:], dtype)
    jitter = None if step_jitter is None else jnp.asarray(step_jitter, dtype)
    stan = None if uturn_stan is None else jnp.bool_(True)
    chain = Chain(index, key, scalar, initial_metric, None, row, jitter, stan)
    chains = _repeat(chain, num_lanes)._replace(data=_chain_data(data, num_lanes))
    return _repeat(lane, num_lanes), chains


@partial(jax.jit, static_argnums=1)
def _broadcast_data(row, width):
    return jnp.broadcast_to(row, (width,) + jnp.shape(row))


def _chain_data(data, width, broadcast=_broadcast_data):
    # Slice host datasets before creating their per-lane device buffers.
    return jax.tree.map(lambda x: broadcast(x[0], width), data)


def _repeat(tree, n):
    # A separate array for every field, so each can be donated on its own.
    return jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + jnp.shape(x)), tree)


def _empty(
    num_lanes,
    dim,
    dtype,
    max_depth,
    buffer_size,
    data,
    metric=None,
    chart=None,
    step_jitter=None,
    uturn_stan=True,
    checked=False,
):
    lanes, chains = _empty_lanes(
        num_lanes,
        dim,
        dtype,
        max_depth,
        data,
        metric,
        chart,
        step_jitter,
        uturn_stan,
        checked,
    )
    index = jnp.int32(0)
    scalar, vector = jnp.zeros((), dtype), jnp.zeros(dim, dtype)
    row = None if chart is None else jnp.zeros(jnp.shape(chart)[1:], dtype)
    record = Record(index, index, vector, scalar, index, False, False, scalar, row)
    state = State(
        lanes=lanes,
        records=_repeat(record, buffer_size),
        num_records=jnp.zeros((), jnp.int32),
        num_iterations=jnp.zeros((), jnp.int32),
        num_evaluations=jnp.zeros((), jnp.int32),
    )
    return state, chains


def _density_inputs(chain):
    """The arguments of the internal density after the position: (data[, chart])."""
    return (chain.data,) if chain.chart is None else (chain.data, chain.chart)


def _bind_shared_data(logdensity, shared_data):
    # Called inside jit: shared_data is a runtime operand outside the per-lane vmap.
    if shared_data is None:
        return logdensity
    if isinstance(logdensity, CheckedDensity):
        return CheckedDensity(_bind_shared_data(logdensity.evaluate, shared_data))
    return lambda position, _, *chart: logdensity(position, shared_data, *chart)


def _prepare_data(data, queue, *, lower=False):
    """Separate indexed tables for lane refill from one shared runtime argument."""
    if data is None:
        return None, None
    indices = queue.dataset
    if indices is not None:
        if not (
            indices.shape == (len(queue.position),)
            and indices.size
            and np.all(indices == indices[0])
        ):
            return data, None
        row = int(indices[0])
        data = jax.tree.map(lambda x: x[row], data)
    return None, data if lower else jax.device_put(data)


def _dataset_indices(indices, data, num_jobs):
    """Validate indices before an int32 conversion or device gather can alter them."""
    indices = np.asarray(indices)
    if indices.shape != (num_jobs,):
        raise ValueError("jobs.dataset must have one index per job.")
    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError("jobs.dataset must contain integer indices.")
    if indices.size:
        low, high = int(indices.min()), int(indices.max())
        limits = np.iinfo(np.int32)
        if low < limits.min or high > limits.max:
            raise ValueError("jobs.dataset indices must fit in int32.")
    for leaf in jax.tree.leaves(data):
        shape = np.shape(leaf)
        if not shape:
            raise ValueError("Indexed data leaves must have a leading dataset axis.")
        if indices.size and (low < -shape[0] or high >= shape[0]):
            raise ValueError("jobs.dataset indices must be in bounds for every data leaf.")
    return np.asarray(indices, np.int32)


def _prepare_queue(logdensity, jobs, data):
    checked = isinstance(logdensity, CheckedDensity)
    if checked:
        logdensity = logdensity.evaluate
    position = np.asarray(jobs.position)
    if not np.issubdtype(position.dtype, np.floating):
        raise TypeError("`jobs.position` must be a floating point array.")
    dtype = position.dtype
    num_jobs = len(position)
    chart = None if jobs.chart is None else np.asarray(jobs.chart, dtype)
    if chart is not None:
        if chart.ndim < 1 or len(chart) != num_jobs or not np.all(np.isfinite(chart)):
            raise ValueError("jobs.chart must have one finite row per job.")
        logdensity = _chart_last(logdensity, data is not None)
    if data is None:
        logdensity = _without_data(logdensity)
        dataset = np.zeros(num_jobs, np.int32)
    else:
        dataset = (
            None if jobs.dataset is None else _dataset_indices(jobs.dataset, data, num_jobs)
        )
    # Checked in the dtype the sampler integrates with: a step that rounds to zero or
    # overflows there is refused too. A zero step leaves the chain where it is with
    # full acceptance and no divergence, so nothing downstream would report it.
    step_size = np.asarray(jobs.step_size, dtype)
    if step_size.shape != (num_jobs,) or not np.all(
        np.isfinite(step_size) & (step_size > 0)
    ):
        raise ValueError(
            f"jobs.step_size must have shape {(num_jobs,)} and finite positive entries."
        )
    # The queue stays in host memory; the device only ever sees the chains in the lanes.
    queue = Jobs(
        key=np.asarray(jax.random.key_data(jobs.key)),
        position=position,
        step_size=step_size,
        inverse_mass=(
            _validate_factor(jobs.inverse_mass, position.shape, dtype)
            if isinstance(jobs.inverse_mass, MetricFactor)
            else np.asarray(jobs.inverse_mass, dtype)
        ),
        dataset=dataset,
        chart=chart,
    )
    return CheckedDensity(logdensity) if checked else logdensity, queue


def _assignment(active, queue, next_job):
    idle = np.flatnonzero(~np.asarray(active))[: len(queue.position) - next_job]
    if not len(idle):
        return None
    take = np.zeros(len(active), bool)
    job = np.zeros(len(active), np.int32)
    take[idle], job[idle] = True, np.arange(next_job, next_job + len(idle))
    return take, job, jax.tree.map(lambda x: x[job], queue), next_job + len(idle)


def sample(
    logdensity: Callable | CheckedDensity,
    jobs: Jobs,
    num_draws: int,
    *,
    data=None,
    num_lanes: int | None = None,
    max_depth: int = 10,
    buffer_size: int | None = None,
    step_jitter: float = 0.0,
    uturn: str = "stan",
) -> Draws:
    """Draw `num_draws` samples with every chain in `jobs`.

    Parameters
    ----------
    logdensity
        The log density of one chain's target: `logdensity(position)`, or
        `logdensity(position, data_slice)` when `data` is given.  `position` is a vector.
        With `jobs.chart`, the chain's chart follows the position:
        `logdensity(position, chart)` or `logdensity(position, chart, data_slice)`.
        Alternatively pass a `CheckedDensity` with the same arguments.
    jobs
        The chains: keys, positions, step sizes and inverse mass diagonals or factors.
        Transition `t` of a chain uses the key `jax.random.fold_in(key, t)`.
    num_draws
        Draws per chain, a nonnegative integer fitting in int32. Zero returns empty
        host arrays without evaluating the density or allocating device buffers.
    data
        With no `jobs.dataset`, every chain samples `logdensity(position, data)`.
        With one index per job, each array leaf has a leading dataset axis and
        chain j reads its indexed row. If all indices agree, the row is shared.
        Shared data is a runtime argument independent of the number of lanes.
    num_lanes
        A positive integer: how many chains run at the same time. The default is all
        of them. With fewer lanes than chains, a finished lane takes the next chain.
    max_depth
        The largest number of doublings of a trajectory, between 1 and 30 (at most
        `2**max_depth - 1` leapfrog steps per transition).
    buffer_size
        How many finished transitions the batched loop may hold before it hands them to
        host memory.  The draws are returned as NumPy arrays and never accumulate on the
        device.  The default is `max(1024, 4 * num_lanes)`.
    step_jitter
        With `j > 0`, each transition multiplies the chain's step size by its own factor,
        uniform in `[1 - j, 1 + j]` (as Stan's `stepsize_jitter`).  This breaks the
        resonance in which a trajectory fails to detect its U-turn and grows to many
        times its usual length, as on targets that are close to an isotropic Gaussian.
        The default 0 draws no extra random numbers.
    uturn
        The U-turn criterion. "stan" (the default) is Stan's: besides the checks of every
        balanced block of a subtree and of the whole trajectory, it checks each block of
        four or more leaves, and the trajectory at each doubling, across the middle: the
        first half with the first leaf of the second, and the second half with the last
        leaf of the first. It compares the end velocities with the sum of all momenta.
        "numpyro" is the criterion of NumPyro and `blackjax.nuts`, without the checks
        across the middle and with half of each end's momentum left out of that sum;
        with it and no jitter, transition `t` of a chain with a diagonal inverse mass
        is the transition of `blackjax.nuts` with the key `fold_in(key, t)`. Without
        the checks across the middle, a trajectory on a nearly isotropic target can
        miss its U-turn at some step sizes and grow to many times its usual length.
    """
    step_jitter = _check_step_jitter(step_jitter)
    uturn_stan = _check_uturn(uturn)
    num_draws = index(num_draws)
    if not 0 <= num_draws <= np.iinfo(np.int32).max:
        raise ValueError("num_draws must be nonnegative and fit in int32.")
    max_depth = _check_max_depth(max_depth)
    if num_lanes is not None:
        num_lanes = index(num_lanes)
        if num_lanes < 1:
            raise ValueError("num_lanes must be positive.")
    logdensity, queue = _prepare_queue(logdensity, jobs, data)
    num_jobs, dim = queue.position.shape
    dtype = queue.position.dtype
    num_lanes = num_jobs if num_lanes is None else min(num_lanes, num_jobs)
    buffer_size = max(1024, 4 * num_lanes) if buffer_size is None else buffer_size
    buffer_size = max(buffer_size, num_lanes)

    shape = (num_jobs, num_draws)
    draws = Draws(
        position=np.empty(shape + (dim,), dtype),
        logdensity=np.empty(shape, dtype),
        num_integration_steps=np.empty(shape, np.int32),
        is_divergent=np.empty(shape, bool),
        is_turning=np.empty(shape, bool),
        acceptance_rate=np.empty(shape, dtype),
        num_iterations=0,
        num_evaluations=0,
    )
    if num_draws == 0 or num_jobs == 0:
        return draws

    data, shared_data = _prepare_data(data, queue)

    def collect(state):
        """Move the finished transitions from the record buffer to `draws`."""
        records = jax.tree.map(
            lambda x: np.asarray(x)[: int(state.num_records)], state.records
        )
        for name in Record._fields:
            if name in Draws._fields:  # what a record tells about its draw
                getattr(draws, name)[records.job, records.draw] = getattr(records, name)
        return state._replace(num_records=jnp.zeros((), jnp.int32))

    refill, loop = _compiled(logdensity, max_depth)
    state, chains = _empty(
        num_lanes,
        dim,
        dtype,
        max_depth,
        buffer_size,
        data,
        queue.inverse_mass,
        queue.chart,
        step_jitter,
        uturn_stan,
        isinstance(logdensity, CheckedDensity),
    )
    next_job = num_iterations = num_evaluations = 0
    while True:
        assignment = _assignment(state.lanes.active, queue, next_job)
        if assignment is not None:
            take, job, rows, next_job = assignment
            state, chains = refill(state, chains, take, job, rows, data, shared_data)
            _raise_if_failed(state.lanes, chains, start=True, elapsed=num_iterations)
        state = loop(state, chains, shared_data, jnp.int32(num_draws), next_job < num_jobs)
        _raise_if_failed(state.lanes, chains, elapsed=num_iterations)
        num_iterations += int(state.num_iterations)
        num_evaluations += int(state.num_evaluations)
        done = not np.any(state.lanes.active)
        if done or int(state.num_records) + num_lanes > buffer_size:
            state = collect(state)
        if done and next_job == num_jobs:
            break
    return draws._replace(num_iterations=num_iterations, num_evaluations=num_evaluations)


@lru_cache(maxsize=16)
def _without_data(logdensity):
    return lambda position, _, *chart: logdensity(position, *chart)


@lru_cache(maxsize=16)
def _chart_last(logdensity, with_data):
    """The internal argument order (position, data, chart) of `logdensity(position, chart
    [, data])`; `_without_data` then drops the data."""
    if with_data:
        return lambda position, data, chart: logdensity(position, chart, data)
    return logdensity
