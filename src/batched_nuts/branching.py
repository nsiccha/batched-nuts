"""Branch a streaming run from completed transitions of its original chains."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from itertools import islice
from operator import index
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from batched_nuts.nuts import _bind_shared_data, _raise_if_failed, _start_lanes
from batched_nuts.warmup import _rechart_position

if TYPE_CHECKING:
    from batched_nuts.stream import DrawBatch


class Parent(NamedTuple):
    """Available source rounds for one frozen original chain on its target dataset.

    `draw_round` is the completion round of its latest retained draw, None before the
    first. `warmup_rounds` holds those of its saved warmup transitions, oldest first. It is
    empty without `Branching.warmup_history`, and for a chain that PooledStreaming froze
    before it completed a transition.
    """

    job: int
    dataset: int
    draw_round: int | None
    warmup_rounds: tuple[int, ...]


class Branch(NamedTuple):
    """Request a child from an advertised round. Settle counts discarded transitions."""

    parent: int
    source_round: int
    settle: int | None = None


class BranchOrigin(NamedTuple):
    """Lineage for a newly admitted child, with rounds on the stream's clock."""

    job: int
    parent: int
    dataset: int
    source_round: int
    warmup: bool
    admission_round: int
    settle: int


@dataclass(frozen=True)
class Branching:
    """Call choose(batch, eligible_parents, remaining_width) to request children."""

    key: jax.Array
    ready_target: int
    max_chains: int
    choose: Callable[["DrawBatch", tuple[Parent, ...], int], Iterable[Branch] | None]
    warmup_history: int = 0


class _History(NamedTuple):
    """The last H completed warmup transitions per original chain, on device.

    Each saved position carries the round in which its transition completed, on the
    stream's clock. A chain can freeze part way through a trajectory, or before it has
    completed one, so the freeze round does not date its last completed transition.
    Rounds start at one: a zero marks a slot that holds nothing yet. With a Centering a
    warming chain changes charts, so each position also keeps the chart it is in.
    """

    positions: jax.Array
    rounds: jax.Array
    next_slot: jax.Array
    charts: jax.Array | None = None

    @classmethod
    def empty(cls, roots, capacity, dim, dtype, chart_shape=None):
        return cls(
            jnp.zeros((roots, capacity, dim), dtype),
            jnp.zeros((roots, capacity), jnp.int32),
            jnp.zeros(roots, jnp.int32),
            None
            if chart_shape is None
            else jnp.zeros((roots, capacity, *chart_shape), dtype),
        )

    def record(self, done, records, round_number):
        roots, capacity = self.rounds.shape
        finished = done[:roots]
        # An out-of-bounds slot on unfinished rows drops that write.
        row = jnp.arange(roots)
        col = jnp.where(finished, self.next_slot, capacity)

        def write(saved, new):
            return saved.at[row, col].set(new[:roots], mode="drop")

        return _History(
            write(self.positions, records.position),
            self.rounds.at[row, col].set(round_number, mode="drop"),
            jnp.where(finished, (self.next_slot + 1) % capacity, self.next_slot),
            None if self.charts is None else write(self.charts, records.chart),
        )


class _Source(NamedTuple):
    """A completed transition that a child can start from, on the host."""

    position: np.ndarray
    chart: np.ndarray | None  # with a Centering, the chart the position is in


def _in_charts(centering, positions, old, new):
    """The coordinates in charts `new` of the model points that `positions` are in `old`.
    A position whose two charts are equal keeps its bits."""
    moved = jax.vmap(partial(_rechart_position, centering))(positions, old, new)
    same = jnp.all((old == new).reshape(len(old), -1), axis=1)
    return jnp.where(same[:, None], positions, moved)


@partial(jax.jit, static_argnums=(0, 1))
def _grow(
    target, centering, lanes, chains, stats, keys, parents, sources, key_words, shared_data
):
    """Initialize new rows with frozen parent tuning, then concatenate the states.

    The frozen tuning includes the chart. With a Centering, a source from warmup can be in
    an earlier chart of its parent: the child starts from the same model point.
    """

    def append(existing, extra):
        return jax.tree.map(lambda a, b: jnp.concatenate((a, b)), existing, extra)

    def select(tree):
        return jax.tree.map(lambda x: x[parents], tree)

    child_jobs = chains.job.size + jnp.arange(parents.size, dtype=jnp.int32)
    seed = jax.random.wrap_key_data(key_words)
    new_keys = jax.vmap(partial(jax.random.fold_in, seed))(child_jobs)
    children = select(chains)._replace(job=child_jobs, key=new_keys)
    positions = sources.position
    if centering is not None:
        positions = _in_charts(centering, positions, sources.chart, children.chart)
    starts = _start_lanes(
        _bind_shared_data(target, shared_data), select(lanes), children, positions
    )
    if stats is not None:
        # A source is frozen. Its terminal phase makes the mixed step advance the
        # child with its fitted tuning while other original chains are still warming.
        stats = append(stats, select(stats))
        keys = append(keys, new_keys)
    return append(lanes, starts), append(chains, children), stats, keys


class _Branches:
    def __init__(self, policy, datasets, buffer_size, target, centering=None):
        self.target = target
        self.centering = centering
        self.policy = policy
        self.datasets = np.asarray(datasets)
        self.width = len(datasets)
        if not 1 <= index(policy.ready_target) <= self.width:
            raise ValueError("ready_target must be between one and the initial width.")
        if not self.width <= index(policy.max_chains) <= np.iinfo(np.int32).max:
            raise ValueError("max_chains must cover the initial width and fit in int32.")
        if buffer_size is not None and index(buffer_size) < policy.max_chains:
            raise ValueError("An explicit buffer_size must cover max_chains.")
        if not callable(policy.choose):
            raise TypeError("choose must be callable.")
        if index(policy.warmup_history) < 0:
            raise ValueError("warmup_history must be nonnegative.")
        # Derive child keys on the same device as the chains at admission. The
        # caller can supply a key committed to a different device.
        self.key_words = np.asarray(jax.random.key_data(policy.key))
        if jax.random.wrap_key_data(self.key_words).shape:
            raise ValueError("Branching requires one random key.")
        self.history = [{} for _ in datasets]
        self.latest = [None] * self.width
        self.settling = np.zeros(self.width, np.int64)

    @property
    def room(self):
        return self.policy.max_chains - self.width

    def save_frozen(self, history, newly_ready):
        roots = np.flatnonzero(newly_ready[: len(self.datasets)])
        if not len(roots) or self.width == self.policy.max_chains:
            return
        saved = jax.device_get(jax.tree.map(lambda x: x[roots], history))
        for k, root in enumerate(roots):
            times = saved.rounds[k]
            # Oldest first: once the ring has wrapped, its next slot holds the oldest.
            # A chain that froze before completing a transition has no filled slot.
            order = (np.arange(len(times)) + saved.next_slot[k]) % len(times)
            self.history[root] = {
                int(times[i]): self.source(saved.positions, saved.charts, (k, i))
                for i in order
                if times[i] > 0
            }

    def source(self, positions, charts, row):
        chart = None if self.centering is None else charts[row].copy()
        return _Source(positions[row].copy(), chart)

    def retained(self, batch):
        records = batch.records
        discard = self.settling[records.job]
        if np.any(discard):
            keep = records.draw >= discard
            records = jax.tree.map(lambda x: x[keep], records)
            records = records._replace(
                draw=records.draw - discard[keep].astype(records.draw.dtype)
            )
            batch = batch._replace(
                records=records, completion_rounds=batch.completion_rounds[keep]
            )
        return batch

    def choose(self, batch, frozen):
        room = self.room
        if not room:
            return (), None
        ids, reverse_indices = np.unique(batch.records.job[::-1], return_index=True)
        for job, offset in zip(ids, reverse_indices, strict=True):
            if job < len(self.latest):
                i = -1 - offset
                records = batch.records
                self.latest[job] = (
                    int(batch.completion_rounds[i]),
                    self.source(records.position, records.chart, i),
                )

        ready = np.flatnonzero(frozen[: len(self.datasets)])
        groups, counts = np.unique(self.datasets[ready], return_counts=True)
        eligible = ready[
            np.isin(self.datasets[ready], groups[counts >= self.policy.ready_target])
        ]
        if not len(eligible):
            return (), None
        parents = tuple(
            Parent(
                int(i),
                int(self.datasets[i]),
                self.latest[i][0] if self.latest[i] is not None else None,
                tuple(self.history[i]),
            )
            for i in eligible
        )
        requests = self.policy.choose(batch, parents, room)
        if requests is None:
            return (), None
        requests = tuple(islice(requests, room + 1))
        if len(requests) > room:
            raise ValueError("Branch requests exceed max_chains.")
        allowed = set(eligible)
        origins, sources = [], []
        for i, req in enumerate(requests):
            parent, source = index(req.parent), index(req.source_round)
            if parent not in allowed:
                raise ValueError("Branch parent must be an eligible frozen original chain.")
            latest = self.latest[parent]
            warmup = latest is None or source != latest[0]
            if warmup:
                point = self.history[parent].get(source)
                if point is None:
                    raise ValueError("Source round is not available for this parent.")
                if req.settle is None:
                    raise ValueError("Choose a settling period for a warmup source.")
            else:
                point = latest[1]
            settle = 0 if req.settle is None else index(req.settle)
            if not 0 <= settle <= np.iinfo(np.int32).max:
                raise ValueError("settle must be a nonnegative int32 transition count.")
            origins.append(
                BranchOrigin(
                    self.width + i,
                    parent,
                    int(self.datasets[parent]),
                    source,
                    warmup,
                    batch.num_rounds,
                    settle,
                )
            )
            sources.append(point)
        if not origins:
            return (), None
        return tuple(origins), jax.tree.map(lambda *rows: np.stack(rows), *sources)

    def grow(self, state, chains, stats, keys, origins, sources, shared_data):
        parents = np.array([b.parent for b in origins], np.int32)
        lanes, chains, stats, keys = _grow(
            self.target,
            self.centering,
            state.lanes,
            chains,
            stats,
            keys,
            parents,
            sources,
            self.key_words,
            shared_data,
        )
        _raise_if_failed(lanes, chains, start=True, elapsed=origins[0].admission_round)
        self.width += len(origins)
        self.settling = np.r_[self.settling, [b.settle for b in origins]]
        if self.width == self.policy.max_chains:
            self.history.clear()
            self.latest.clear()
        extra = self.width - state.records.job.size
        if extra > 0:

            def extend(x):
                return jnp.concatenate((x, jnp.zeros((extra, *x.shape[1:]), x.dtype)))

            state = state._replace(records=jax.tree.map(extend, state.records))
        return state._replace(lanes=lanes), chains, stats, keys
