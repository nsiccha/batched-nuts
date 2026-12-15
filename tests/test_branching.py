"""Children match separate chains started from the same parent endpoint and tuning."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import batched_nuts.stream as stream
from batched_nuts import (
    AdaptiveWindows,
    Branch,
    Branching,
    Centering,
    DiagonalAdaptation,
    FixedWindows,
    Jobs,
    MetricFactor,
    PooledStreaming,
    StructuredAdaptation,
    sample,
    sample_batches,
    warmup,
)
from batched_nuts.branching import _Branches, _History, _in_charts
from batched_nuts.nuts import Record


def density(q):
    return -0.5 * (q[0] ** 2 + (q[1] + 0.75 * q[0]) ** 2)


def draws(batches, job):
    records = jax.tree.map(lambda *x: np.concatenate(x), *(b.records for b in batches))
    rows = records.job == job
    rounds = np.concatenate([b.completion_rounds for b in batches])[rows]
    return jax.tree.map(lambda x: x[rows], records), rounds


def compare_child(density, trained, start, origin, key, batches, depth, data=None):
    p = origin.parent
    jobs = Jobs(
        jax.random.fold_in(key, origin.job)[None],
        start[None],
        trained.step_size[p : p + 1],
        jax.tree.map(lambda x: x[p : p + 1], trained.inverse_mass),
        None if data is None else trained.dataset[p : p + 1],
        None if trained.chart is None else trained.chart[p : p + 1],
    )
    ref = sample(density, jobs, 150, max_depth=depth, data=data)
    rec, rounds = draws(batches, origin.job)
    ends = origin.admission_round + np.cumsum(ref.num_integration_steps[0])
    select = (ends <= batches[-1].num_rounds) & (np.arange(len(ends)) >= origin.settle)
    assert len(rec.job) > 0
    np.testing.assert_array_equal(rounds, ends[select])
    np.testing.assert_array_equal(rec.draw, np.arange(select.sum()))
    # Rounding differs between the two programs and grows along the chain, to 2e-10 by
    # draw 43 on some CPUs. Another trajectory differs by order one.
    for name in ref._fields[:6]:
        np.testing.assert_allclose(
            getattr(rec, name), getattr(ref, name)[0, select], atol=1e-8, rtol=1e-8
        )


def test_branch_from_freeze_and_from_draw_while_incumbents_continue(monkeypatch):
    jobs = Jobs(
        jax.random.split(jax.random.key(12), 3),
        np.zeros((3, 2)),
        np.array([0.003, 0.2, 1.0]),
        np.ones((3, 2)),
    )
    schedule = AdaptiveWindows(
        first_window=8,
        growth=1,
        clock="transitions",
        tolerance=100,
        max_windows=4,
        final_window=4,
        evidence="selected",
    )
    kwargs = dict(schedule=schedule, max_depth=4)
    trained = warmup(density, jobs, **kwargs)
    freezes = trained.num_evaluations.sum(1)
    kwargs.update(buffer_size=10, max_rounds=240, rounds_per_batch=17)
    reference = list(sample_batches(density, jobs, **kwargs))
    widths = []
    original_mixed = stream._mixed_loop

    def traced_mixed(*args, **kwargs):
        kernel = original_mixed(*args, **kwargs)

        def run(state, *args):
            widths.append(state.lanes.active.size)
            return kernel(state, *args)

        return run

    monkeypatch.setattr(stream, "_mixed_loop", traced_mixed)

    def choose(batch, parents, room):
        p = parents[0]
        if room == 2:
            assert batch.num_rounds == freezes.min()
            assert p.warmup_rounds[-1] == freezes[p.job]
            assert len(p.warmup_rounds) == 2
            return [Branch(p.job, p.warmup_rounds[-1], settle=3)]
        if p.draw_round is not None and batch.num_rounds >= 145:
            return [Branch(p.job, p.draw_round)]

    branch = Branching(jax.random.key(721), 1, 5, choose, warmup_history=2)
    events = []
    batches = list(
        sample_batches(density, jobs, branching=branch, on_warmup=events.extend, **kwargs)
    )
    assert list(dict.fromkeys(widths)) == [3, 4]
    origins = [o for b in batches for o in b.branches]
    assert [o.job for o in origins] == [3, 4]
    assert origins[0].admission_round < max(freezes) < origins[1].admission_round
    assert [o.warmup for o in origins] == [True, False]
    assert sorted((e.job, e.round) for e in events if e.frozen) == list(enumerate(freezes))
    for job in range(3):
        (rec, r), (control, cr) = draws(batches, job), draws(reference, job)
        np.testing.assert_array_equal(r, cr)
        for actual, expected in zip(rec, control, strict=True):
            if expected is None:  # an optional field (Record.chart) these jobs leave out
                assert actual is None
                continue
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
    for origin in origins:
        rec, r = draws(reference, origin.parent)
        start = (
            trained.jobs.position[origin.parent]
            if origin.warmup
            else rec.position[r == origin.source_round][0]
        )
        compare_child(density, trained.jobs, start, origin, branch.key, batches, 4)


def target(q, center):
    return -0.5 * jnp.dot(q - center, q - center)


def test_earlier_warmup_endpoint_with_parent_dataset_and_factor():
    keys = jax.random.split(jax.random.key(14), 3)
    datasets = np.array([1, 0, 1])
    data = jax.device_put(np.array([[0.0, 0.0], [4.0, -3.0]]), jax.devices()[-1])
    metric = MetricFactor.from_low_rank(
        np.ones((3, 2)), np.ones((3, 2, 1)) * 0.2, np.ones((3, 1, 1))
    )
    jobs = Jobs(keys, np.zeros((3, 2)), np.full(3, 0.25), metric, datasets)
    config = dict(
        data=data,
        schedule=FixedWindows((1,), 3, clock="transitions"),
        structured=StructuredAdaptation(max_reflections=0, capacity=4),
        max_depth=3,
    )
    trained = warmup(target, jobs, **config)
    # End a separate warmup after its second trajectory. This selects exactly
    # the position visited inside the full run's three-transition final window.
    shorter = dict(config, schedule=FixedWindows((1,), 1, clock="transitions"))
    interior = warmup(target, jobs, **shorter)

    def choose(batch, parents, room):
        assert [(p.job, p.dataset) for p in parents] == [(0, 1), (2, 1)]
        p = parents[-1]
        assert len(p.warmup_rounds) == 4
        assert p.warmup_rounds[1] == interior.num_evaluations[p.job].sum()
        assert p.warmup_rounds[-1] == trained.num_evaluations[p.job].sum()
        return [Branch(p.job, p.warmup_rounds[1], settle=2)] * room

    branch_key = jax.device_put(jax.random.key(7), jax.devices()[0])
    branch = Branching(branch_key, 2, 5, choose, warmup_history=4)
    batches = list(sample_batches(target, jobs, branching=branch, max_rounds=120, **config))
    origins = [o for b in batches for o in b.branches]
    assert len(origins) == 2
    for origin in origins:
        assert origin.dataset == 1 and origin.parent == 2
        assert origin.source_round < origin.admission_round
        compare_child(
            target,
            trained.jobs,
            interior.jobs.position[2],
            origin,
            branch.key,
            batches,
            3,
            data,
        )
    assert not np.array_equal(draws(batches, 3)[0].position, draws(batches, 4)[0].position)


def test_no_cross_target_gate_and_no_admission_at_deadline():
    jobs = Jobs(
        jax.random.split(jax.random.key(18), 2),
        np.zeros((2, 2)),
        np.ones(2),
        np.ones((2, 2)),
        dataset=np.arange(2),
    )

    def unexpected(*args):
        pytest.fail("no target should be eligible for admission")

    branching = Branching(jax.random.key(81), 2, 3, unexpected)
    args = dict(data=np.zeros((2, 2)), branching=branching, max_depth=1, max_rounds=7)
    batches = list(sample_batches(target, jobs, **args))
    assert all(not b.branches for b in batches)
    assert sum(len(b.records.job) for b in batches) == 14
    args.update(branching=replace(branching, ready_target=1), max_rounds=1)
    assert not next(sample_batches(target, jobs, **args)).branches


def test_partial_and_total_warmup_failure():
    def scaled(q, precision):
        return -0.5 * precision * jnp.dot(q, q)

    jobs = Jobs(
        jax.random.split(jax.random.key(12), 2),
        np.zeros((2, 2)),
        np.full(2, 0.2),
        np.ones((2, 2)),
        np.arange(2),
    )
    schedule = AdaptiveWindows(
        first_window=10,
        growth=1,
        tolerance=100,
        max_windows=3,
        final_window=4,
        clock="transitions",
    )

    def choose(batch, parents, room):
        assert [p.job for p in parents] == [0]
        if parents[0].draw_round is not None:
            return [Branch(0, parents[0].draw_round)]

    args = dict(
        schedule=schedule,
        branching=Branching(jax.random.key(34), 1, 3, choose),
        max_rounds=400,
        max_depth=3,
        rounds_per_batch=51,
    )
    mixed = list(sample_batches(scaled, jobs, data=jnp.array([1.0, 0.0]), **args))
    np.testing.assert_array_equal(np.concatenate([b.failed_jobs for b in mixed]), [1])
    assert len(draws(mixed, 2)[1]) > 0
    exhausted = list(sample_batches(scaled, jobs, data=jnp.zeros(2), **args))
    assert sorted(np.concatenate([b.failed_jobs for b in exhausted])) == [0, 1]
    assert all(not b.branches for b in exhausted)


def test_default_buffer_grows_only_at_admission():
    jobs = Jobs(
        jax.random.split(jax.random.key(33), 1),
        np.zeros((1, 2)),
        np.ones(1),
        np.ones((1, 2)),
    )

    def choose(batch, parents, room):
        return [Branch(0, parents[0].draw_round)] * room

    # Raw two-word keys are accepted alongside typed keys.
    policy = Branching(jax.random.PRNGKey(46), 1, 257, choose)
    first, second = sample_batches(
        density, jobs, branching=policy, max_depth=1, max_rounds=2
    )
    assert first.records.job.tolist() == [0] and len(first.branches) == 256
    np.testing.assert_array_equal(second.records.job, np.arange(257))
    np.testing.assert_array_equal(second.completion_rounds, np.full(257, 2))


def test_invalid_requests_and_finite_limits():
    jobs = Jobs(
        jax.random.split(jax.random.key(19), 1),
        np.zeros((1, 2)),
        np.ones(1),
        np.ones((1, 2)),
    )
    policy = Branching(jax.random.key(2), 1, 2, lambda *args: (), warmup_history=2)
    args = dict(schedule=FixedWindows((1,), 1, clock="transitions"), max_depth=1)
    for requests, message in [
        ([Branch(1, 1)], "eligible frozen"),
        ([Branch(0, 100)], "not available"),
        ([Branch(0, 1)], "settling period"),
        ([Branch(0, 1, -1)], "nonnegative"),
        ([Branch(0, 1, 0)] * 2, "exceed max_chains"),
    ]:

        def choose(batch, parents, room, requests=requests):
            return requests

        with pytest.raises(ValueError, match=message):
            next(
                sample_batches(
                    density, jobs, branching=replace(policy, choose=choose), **args
                )
            )
    with pytest.raises(ValueError, match="buffer_size"):
        next(sample_batches(density, jobs, branching=policy, buffer_size=1, **args))
    with pytest.raises(ValueError, match="ready_target"):
        next(
            sample_batches(density, jobs, branching=replace(policy, ready_target=2), **args)
        )
    assert list(sample_batches(density, jobs, branching=policy, max_rounds=0, **args)) == []


def test_history_ring_dates_each_position_and_skips_unfinished_chains():
    # Three original chains and one child lane, two slots per chain.
    history = _History.empty(3, 2, 1, np.float64, (1,))
    for round_number, done, positions in [
        (1, [True, False, False, True], [1.0, 2.0, 3.0, 0.5]),
        (3, [True, True, False, False], [4.0, 5.0, 6.0, 0.5]),
        (4, [True, False, False, True], [7.0, 8.0, 9.0, 0.5]),
    ]:
        position = jnp.asarray(positions)[:, None]
        record = Record(None, None, position, *[None] * 5, chart=position / 10)
        history = history.record(jnp.asarray(done), record, round_number)
    np.testing.assert_array_equal(history.rounds, [[4, 3], [3, 0], [0, 0]])
    np.testing.assert_array_equal(history.positions[..., 0], [[7, 4], [5, 0], [0, 0]])
    np.testing.assert_array_equal(history.charts, history.positions / 10)
    np.testing.assert_array_equal(history.next_slot, [1, 1, 0])

    policy = Branching(jax.random.key(0), 1, 5, lambda *args: (), warmup_history=2)
    centering = Centering([0], lambda q: (0.0, 0.0))
    branches = _Branches(policy, np.zeros(3, np.int32), None, None, centering)
    branches.save_frozen(history, np.array([True, True, True, False]))
    # Oldest first after the ring wrapped; nothing for a chain that completed nothing.
    assert [list(saved) for saved in branches.history] == [[3, 4], [3], []]
    assert branches.history[0][4] == (7, 0.7) and branches.history[0][3] == (4, 0.4)
    assert branches.history[1][3] == (5, 0.5)


FIXED = DiagonalAdaptation(estimator="fixed")
POOLED = dict(schedule=PooledStreaming(tolerance=1.5), diagonal=FIXED, max_depth=8)


def normal(q):
    return -0.5 * jnp.sum(q * q)


def pooled_jobs(seed, first_step=0.5, first_metric=1.0, n=8):
    """Gaussian chains; the first can be given a step size and a metric of its own."""
    position = np.random.default_rng(seed).standard_normal((n, 2))
    step = np.r_[first_step, np.full(n - 1, 0.5)]
    metric = np.vstack([np.full(2, first_metric), np.ones((n - 1, 2))])
    return Jobs(jax.random.split(jax.random.key(seed), n), position, step, metric)


def first_warmup_transitions(density, jobs, depth):
    """Each chain's first warmup transition, replayed on its own from its warmup key."""
    keys = jax.vmap(jax.random.split)(jobs.key)[:, 0]
    return sample(density, jobs._replace(key=keys), 1, max_depth=depth)


def pooled_offers(jobs, history, max_rounds=60, **options):
    """A pooled stream that declines every offer: the parents at each offer, each
    chain's freeze event and the batches."""
    offers, events = [], []
    policy = Branching(
        jax.random.key(42),
        1,
        len(jobs.position) + 1,
        lambda batch, parents, room: offers.append(parents),
        warmup_history=history,
    )
    batches = list(
        sample_batches(
            normal,
            jobs,
            branching=policy,
            on_warmup=events.extend,
            max_rounds=max_rounds,
            buffer_size=64,
            **POOLED,
            **options,
        )
    )
    return offers, {e.job: e for e in events if e.frozen}, batches


def test_a_parent_that_froze_before_its_first_transition_offers_no_warmup_round():
    # Chain 0's own step size is far above the others'. It takes the shared estimates in
    # the round they settle, part way through its first trajectory. Until 0.1.27 saving
    # its empty history raised an IndexError and ended the stream.
    jobs = pooled_jobs(1, first_step=100.0, first_metric=1e-10)
    offers, frozen, batches = pooled_offers(jobs, 512, rounds_per_batch=10)
    assert frozen[0].num_transitions == 0
    assert [p.job for p in offers[0]] == list(range(8))
    assert offers[0][0].warmup_rounds == () and offers[0][0].draw_round is None
    for p in offers[0][1:]:
        assert len(p.warmup_rounds) == frozen[p.job].num_transitions > 0
    # The stream goes on: the chain draws, and that draw is what it then offers.
    assert len(draws(batches, 0)[1]) > 0
    assert offers[-1][0].warmup_rounds == () and offers[-1][0].draw_round is not None


@pytest.mark.parametrize("seed", [2, 4])
def test_warmup_rounds_are_the_rounds_in_which_the_transitions_completed(seed):
    jobs = pooled_jobs(seed)
    first = first_warmup_transitions(normal, jobs, 8).num_integration_steps[:, 0]
    offers, frozen, _ = pooled_offers(jobs, 512)
    parents = offers[0]
    assert [p.job for p in parents] == list(range(8))
    abandoned = 0
    for p in parents:
        event = frozen[p.job]
        assert len(p.warmup_rounds) == event.num_transitions
        assert p.warmup_rounds[0] == first[p.job]
        assert np.all(np.diff(p.warmup_rounds) > 0)
        assert p.warmup_rounds[-1] <= event.round
        abandoned += p.warmup_rounds[-1] < event.round
    # Until 0.1.27 the last completed transition was dated at the freeze round, and the
    # earlier ones counted back from it: wrong for every chain that froze part way
    # through a trajectory.
    assert abandoned > 0
    rounds = [p.warmup_rounds for p in parents]
    # The same rounds when the loop is re-entered at checkpoints, and from a ring that
    # has wrapped.
    chunked = pooled_offers(jobs, 512, rounds_per_batch=3)[0][0]
    assert [p.warmup_rounds for p in chunked] == rounds
    wrapped = pooled_offers(jobs, 2)[0][0]
    assert [p.warmup_rounds for p in wrapped] == [r[-2:] for r in rounds]


def test_a_child_starts_from_the_transition_that_completed_in_its_source_round():
    jobs = pooled_jobs(2)
    first = first_warmup_transitions(normal, jobs, 8)
    trained = warmup(normal, jobs, **POOLED)

    def choose(batch, parents, room):
        # A parent that froze part way through a trajectory, from its first transition.
        p = next(p for p in parents if p.warmup_rounds[-1] < batch.num_rounds)
        return [Branch(p.job, p.warmup_rounds[0], settle=0)]

    branch = Branching(jax.random.key(42), 1, 9, choose, warmup_history=512)
    options = dict(max_rounds=150, buffer_size=64, **POOLED)
    batches = list(sample_batches(normal, jobs, branching=branch, **options))
    (origin,) = (o for b in batches for o in b.branches)
    assert origin.warmup
    assert origin.source_round == first.num_integration_steps[origin.parent, 0]
    start = first.position[origin.parent, 0]
    compare_child(normal, trained.jobs, start, origin, branch.key, batches, 8)
    # The original chains draw as they do without branching or history.
    reference = list(sample_batches(normal, jobs, **options))
    for job in range(8):
        (rec, r), (control, cr) = draws(batches, job), draws(reference, job)
        np.testing.assert_array_equal(r, cr)
        np.testing.assert_allclose(rec.position, control.position, rtol=1e-10, atol=1e-10)


EFFECTS = np.arange(2, 5)
OBSERVED = np.array([6.0, 1.0, 3.0])


def population(q):
    return q[0], q[1]


def to_effects(q, chart):
    """The effects themselves, from coordinates `c mu + z exp(c log_s)` in chart c."""
    mu, log_s = population(q)
    return mu + (q[EFFECTS] - chart * mu) * np.exp((1 - chart) * log_s)


def from_effects(q, effects, chart):
    mu, log_s = population(q)
    return np.r_[mu, log_s, chart * mu + (effects - mu) * np.exp((chart - 1) * log_s)]


def test_sources_change_charts_at_the_same_model_point():
    q = np.random.default_rng(5).normal(size=(3, 5))
    old = np.array([[0.1, 0.5, 1.0], [0.3, 0.3, 0.3], [0.0, 0.0, 0.7]])
    new = np.array([[0.9, 0.0, 1.0], [0.3, 0.3, 0.3], [1.0, 0.0, 0.7]])
    moved = np.asarray(_in_charts(Centering(EFFECTS, population), q, old, new))
    for start, point, before, after in zip(moved, q, old, new, strict=True):
        effects = to_effects(point, before)
        np.testing.assert_allclose(start, from_effects(point, effects, after), rtol=1e-12)
        np.testing.assert_allclose(to_effects(start, after), effects, rtol=1e-12)
    np.testing.assert_array_equal(moved[1], q[1])  # equal charts: the same bits


def hierarchy(q, chart):
    """Three effects around mu = q[0] with scale exp(q[1]), observed with noise 0.2."""
    mu, log_s = population(q)
    z = (q[EFFECTS] - chart * mu) * jnp.exp(-chart * log_s)
    effects = mu + z * jnp.exp(log_s)
    prior = -0.5 * ((mu - 4.0) ** 2 + ((log_s - 0.5) / 0.3) ** 2 + jnp.sum(z * z))
    likelihood = -0.5 * jnp.sum(((OBSERVED - effects) / 0.2) ** 2)
    return prior + likelihood - jnp.sum(chart) * log_s


@pytest.mark.parametrize("learned", [True, False])
def test_children_start_at_the_model_point_of_their_source_in_the_frozen_chart(
    monkeypatch, learned
):
    # With a Centering, warmup moves the chains from the noncentered chart towards the
    # centered one. Until 0.1.27 a child took its source's coordinates as they were, in
    # the frozen chart: another model point. Without one, the jobs' charts stay.
    n, rng = 8, np.random.default_rng(7)
    starts = [
        from_effects(q, OBSERVED + 0.2 * rng.normal(size=3), 0.0)
        for q in np.c_[4 + rng.normal(size=n), 0.5 + 0.3 * rng.normal(size=n)]
    ]
    jobs = Jobs(
        jax.random.split(jax.random.key(7), n),
        np.array(starts),
        np.full(n, 0.05),
        np.ones((n, 5)),
        chart=np.zeros((n, 3)),
    )
    centering = Centering(EFFECTS, population) if learned else None
    schedule = PooledStreaming(tolerance=1.5, centering=centering)
    options = dict(schedule=schedule, diagonal=FIXED, max_depth=4)
    trained = warmup(hierarchy, jobs, **options).jobs
    first = first_warmup_transitions(hierarchy, jobs, 4).position[:, 0]

    def choose(batch, parents, room):
        p = parents[0]
        if room == 3:
            rounds = p.warmup_rounds[0], p.warmup_rounds[-1]
            return [Branch(p.job, source, settle=0) for source in rounds]
        if room == 1 and p.draw_round is not None:
            return [Branch(p.job, p.draw_round)]

    chosen, grow = [], _Branches.grow

    def spy(self, *args):
        sources = args[5]
        charts = sources.chart if learned else np.zeros((len(sources.position), 3))
        chosen.extend(zip(sources.position, charts, strict=True))
        return grow(self, *args)

    monkeypatch.setattr(_Branches, "grow", spy)
    branch = Branching(jax.random.key(23), 1, n + 3, choose, warmup_history=64)
    batches = list(
        sample_batches(
            hierarchy, jobs, branching=branch, max_rounds=400, buffer_size=64, **options
        )
    )
    origins = [o for b in batches for o in b.branches]
    assert [o.warmup for o in origins] == [True, True, False]
    parent = origins[0].parent
    frozen = trained.chart[parent]
    np.testing.assert_allclose(chosen[0][0], first[parent], rtol=1e-10, atol=1e-10)
    # The sources: in the starting chart, in one between it and the frozen one, and a
    # draw, in the frozen chart.
    charts = np.array([chart for _, chart in chosen])
    np.testing.assert_array_equal(charts[0], 0)
    np.testing.assert_array_equal(charts[2], frozen)
    if learned:
        assert np.all(frozen > 0.9) and np.all(charts[1] > 0.9)
        assert np.all(charts[1] != frozen)
    for origin, (position, chart) in zip(origins, chosen, strict=True):
        start = position
        if np.any(chart != frozen):
            start = from_effects(position, to_effects(position, chart), frozen)
        compare_child(hierarchy, trained, start, origin, branch.key, batches, 4)
