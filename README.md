# batched-nuts

The No-U-Turn Sampler (NUTS) for many chains at once in [JAX](https://github.com/jax-ml/jax),
batched by gradient evaluation instead of by transition.

## The problem

The usual way to run many NUTS chains on one device is `jax.vmap` over a NUTS kernel,
for example `blackjax.nuts`. The chains then move in step: a transition of the batch is
over when its *longest* trajectory is. NUTS chooses the length of every trajectory on the
fly, and the lengths differ by powers of two from chain to chain and from one transition
to the next. So in most transitions most chains have finished early and wait, and the
device keeps evaluating gradients for them that are thrown away.

```
by transition (vmapped kernel)            by gradient evaluation (this package)

chain 1  ███·····|█·······|               lane 1  ███|█|███████|██|█████…
chain 2  ████████|███·····|               lane 2  ████████|███|████|███…
chain 3  █·······|████████|               lane 3  █|████████|██|██████…

█ a leapfrog step of the chain    · a gradient that is evaluated and discarded    | a draw
```

## What this package does

The chains run in the *lanes* of one batch. Every iteration of the batched loop makes
exactly one leapfrog step, that is one gradient evaluation, in every lane. What the step
means differs from lane to lane: it may extend a trajectory, complete a subtree, or end a
transition, in which case the lane records its draw and starts its next transition in the
following iteration. No lane waits for another.

There can be more chains than lanes. The chains that are not running wait in a *queue*,
and a lane whose chain has all its draws takes the next chain from it. That chain may
belong to a different posterior: every chain names the slice of the data its log density
reads. This is what keeps a device busy in a simulation study with thousands of small
posteriors.

The transition is the NUTS of Stan and `blackjax.nuts` 1.7.1 (multinomial sampling,
velocity Verlet, at most 10 doublings, a divergence threshold of 1000) with
[Stan's U-turn criterion](#the-u-turn-criterion) by default. With `uturn="numpyro"`, a
diagonal inverse mass and the same random keys, it reproduces the trajectories and
draws of `blackjax.nuts`, as described in [what the tests show](#what-the-tests-show).
For a correlated target, each chain can carry its own
[compact metric factor](#correlated-metrics).

## Usage

Python 3.11 or later, JAX 0.12 or later. From a clone of this repository:

```
pip install .            # the package: needs only jax and numpy
pip install ".[test]"    # also pytest, blackjax and scipy, for the tests and the benchmark
```

```python
import jax
import jax.numpy as jnp

import batched_nuts

jax.config.update("jax_enable_x64", True)


def logdensity(position, data):
    """The target of one chain: a normal distribution, described by one slice of `data`."""
    return -0.5 * jnp.sum(((position - data["mean"]) / data["scale"]) ** 2)


# 50 targets ("datasets") in 4 dimensions.  Their scales are more and more spread out,
# so their chains need longer and longer trajectories.
num_datasets, num_chains, dim = 50, 4, 4
key, mean_key, start_key = jax.random.split(jax.random.key(0), 3)
spread = jnp.linspace(0.0, 3.0, num_datasets)[:, None]
data = {
    "mean": jax.random.normal(mean_key, (num_datasets, dim)),
    "scale": jnp.exp(-spread * jnp.linspace(0.0, 1.0, dim)),
}

# 4 chains per dataset: 200 chains, one row each.
dataset = jnp.repeat(jnp.arange(num_datasets), num_chains)
noise = jax.random.normal(start_key, (len(dataset), dim))
jobs = batched_nuts.Jobs(
    key=jax.random.split(key, len(dataset)),
    position=data["mean"][dataset] + data["scale"][dataset] * noise,
    step_size=0.5 * data["scale"][dataset].min(axis=1),
    inverse_mass=jnp.ones((len(dataset), dim)),
    dataset=dataset,
)

# 32 chains run at a time; the other 168 wait in the queue.
draws = batched_nuts.sample(logdensity, jobs, num_draws=250, data=data, num_lanes=32)

print(draws.position.shape)  # (200, 250, 4): chains, draws, dimensions
print(draws.num_integration_steps.mean(axis=1))  # from 7 to 50 leapfrog steps per draw
useful = draws.num_evaluations / (draws.num_iterations * 32)
print(f"{useful:.0%} of the gradient evaluations advanced a chain")
```

`sample` returns NumPy arrays with the leading axes (chains, draws): `position`,
`logdensity`, and per draw `num_integration_steps`, `is_divergent`, `is_turning` and
`acceptance_rate`, named as in BlackJAX. `num_iterations` counts the iterations of the
batched loop, each of which cost one gradient evaluation per lane, and `num_evaluations`
counts the gradient evaluations that advanced a chain.

When every chain uses the same observations, omit `Jobs.dataset` and pass the
array or pytree directly. For example, `sample_batches(logdensity, jobs, data=obs)`
calls `logdensity(position, obs)` with the original leaf shapes. The sampler passes
one shared dataset into its compiled startup and sampling rounds. Changing values
with the same shapes and dtypes can reuse those programs. The indexed form above
also shares a single row when all jobs select it. These rules apply to `sample`,
`warmup`, `sample_batches` and `lower_sample_batches`.

A log density without data takes the position only: `sample(logdensity, jobs, num_draws)`.
Without `num_lanes`, all chains run at once.

## Reporting model check failures

A gradient can fail a model check at a point that NUTS discards. Checking only
the retained draws misses that failure. To report it, pass `CheckedDensity(evaluate)`
in place of the scalar log density. The JAX function takes the same arguments,
including any chart and data, and returns three results in one call. They are the
scalar log density, its gradient with respect to the position, and a scalar
`int32` code. The sampler uses the gradient directly.

For example, the normal target above has a finite gradient at every finite
position for valid scales. This evaluator assigns code 1 to a nonfinite gradient.

```python
def evaluate(position, data):
    value, grad = jax.value_and_grad(logdensity)(position, data)
    code = jnp.int32(~jnp.all(jnp.isfinite(grad)))
    return value, grad, code


target = batched_nuts.CheckedDensity(evaluate)
try:
    draws = batched_nuts.sample(target, jobs, num_draws=10, data=data, num_lanes=32)
except batched_nuts.DensityCheckError as error:
    for failure in error.failures:
        print(failure.job, failure.code, failure.phase, failure.round)
    raise
```

Only a **positive code** signals a failed check. The model defines its meaning.
With a zero or negative code, the usual rules for numerical errors, points outside
the support and divergences still apply.

`sample`, `warmup` and `sample_batches` raise `DensityCheckError` at the next
return from the device, before delivering that call's events or draws. Earlier
batches remain available. This includes checks during warmup with no draws and
during a child's discarded settling transitions. Each entry in `error.failures`
gives the first positive code for one affected job, even if its proposal was
rejected. The job is the zero-based chain index. The phase is `"initial"`,
`"warmup"` or `"sampling"`. Rounds count batched leapfrog steps from the start
of the run. Initial checks occur at round zero or, for a queued chain or a
child, at the round of admission.

Checked runs keep one check record per lane and require no Python callback
per evaluation. `lower_sample_batches` accepts the same wrapper for inspecting
the compiled programs without running them.

## Optional diagonal warmup

Give each chain an initial step size and positive diagonal inverse mass in `jobs`.
Warmup returns the last positions, frozen parameters and fresh sampling keys together
as `fit.jobs`:

```python
fit = batched_nuts.warmup(logdensity, jobs, data=data, num_lanes=32)
draws = batched_nuts.sample(logdensity, fit.jobs, num_draws=250, data=data, num_lanes=32)
print(fit.num_evaluations[0])  # actual leapfrog count in each window of chain 0
```

With the default settings each chain uses its own gradient-evaluation windows. The default
`window_evaluations=(1000, 2000, 1000)` gives per-window leapfrog budgets.
A chain finishes the trajectory that crosses its budget before starting the next
window. `num_evaluations`, `num_transitions` and `num_divergences` report the
actual counts for each chain and window.

In this configuration the sampler accumulates position and log-density gradient
moments with the probabilities used to select the NUTS proposal. Each completed
trajectory contributes one unit of weight to its window, including its within-trajectory
variance. The diagonal inverse mass estimate is the square root of the ratio of the
two coordinatewise variances. A short window shrinks the log estimate toward the
previous diagonal with a weight of three transitions. Each metric window installs its estimate
before the next momentum draw. The final window tunes only the step size.

Step-size adaptation uses dual averaging on the mean leapfrog acceptance, with
`target_acceptance=0.8` by default. Each metric refit restarts dual averaging.
The final smoothed step size and metric stay fixed during sampling.

### Choosing how the metric learns

For immediate updates with NUTS weights and a per-chain stopping rule:

```python
diagonal = batched_nuts.DiagonalAdaptation(
    evidence="nuts", estimator="position_score", initial="gradient",
    memory="overlapping", switch_interval=80, switch_clock="transitions",
    update_interval=1, shrinkage=0,
)
schedule = batched_nuts.AdaptiveWindows(
    first_window=1000, growth=2, clock="gradients", tolerance=2,
    max_windows=10, final_window=45, final_clock="transitions",
)
fit = batched_nuts.warmup(
    logdensity, jobs, data=data, num_lanes=32, diagonal=diagonal,
    schedule=schedule, acceptance="late_symmetric", restart_dual=False,
)
```

| Choice | What it controls |
| --- | --- |
| `evidence` | `"selected"` uses one draw per transition, including repeats. `"eligible_selected"` skips the starting point and, on a divergent transition, requires a draw more than four steps from the start. `"nuts"` gives each trajectory unit weight and integrates over its proposal probabilities. `"eligible_leaves"` gives each finite noninitial leapfrog point unit weight when its energy increase is below `log(100)`, including leaves of discarded subtrees. |
| `estimator` | `"position"` fits coordinate variances. `"position_score"` fits the square root of position variance divided by gradient variance. `"fixed"` keeps the initial diagonal and tunes the step size. |
| `initial`, `include_initial` | `"provided"` starts from the inverse mass in `jobs`. `"gradient"` uses the clipped reciprocal magnitude of the starting gradient and uses the supplied entry for zero gradients. Set `include_initial=True` to seed the fit with the starting position and gradient once. |
| `memory`, `switch_interval` | `"window"` clears the observations at each switch. `"cumulative"` keeps them. `"overlapping"` collects a second estimate in parallel, promotes it at a switch and starts a new background estimate. Switch at metric-window boundaries (default) or after an integer count in `switch_clock`, which defaults to the metric-window clock. |
| `update_interval` | Install the estimate at each metric-window boundary (default), or additionally after a positive count of transitions or gradients in `update_clock`. A value of 1 with the default transition clock applies the diagonal to the next trajectory. Updates always wait for a complete trajectory. |
| `variance`, `shrinkage` | `"population"` computes centered, weighted population variance. `"pre_update"` measures deviations from the previous running mean as in nutpie, adding within-trajectory variance for NUTS weights. `shrinkage` is the prior weight on the installed log diagonal at each fit (default 3, zero for a full update). The data weight counts trajectories, or individual eligible leaves for the leaf source. Unidentified coordinates keep their previous values. |
| `schedule` | `FixedWindows(metric_windows=(...), final_window=..., clock=...)` specifies the lengths in `"transitions"` or `"gradients"`. `AdaptiveWindows(...)` tests evidence at growing per-chain window boundaries. Both schedules accept a separate `final_clock` for the step-size-only window. `PooledStreaming(...)` shares one online warmup among all chains (below). |
| `acceptance`, `restart_dual` | Dual averaging can use mean acceptance, symmetric acceptance over the leapfrog steps, or symmetric acceptance only during final calibration (`"mean"`, `"symmetric"`, `"late_symmetric"`). `restart_dual=True` restarts the step-size controller at each metric-window boundary. |

The adaptive test estimates a fresh diagonal in each of two consecutive, disjoint windows.
For each coordinate it takes the square root of the ratio of the two estimates. Metric
learning ends when all coordinates are identified and the largest ratio divided by the
smallest is below `tolerance`. The comparison allows a common change of scale that the
step size can absorb. It measures stability of the diagonal shape. Posterior accuracy still
requires diagnostics on retained draws. Set `AdaptiveWindows(evidence=...)` to give this
test a different source from the fitted metric. On exhaustion of `max_windows` warmup
raises an error identifying the affected jobs. Unused metric windows have zero counts.
The last column always records final step-size calibration.

### Pooled streaming warmup

When at least two chains target the same posterior, the chains can share one warmup.
It is shortest when they start near the posterior, for example from draws of a fitted
initializer. Set `PooledStreaming()`:

```python
schedule = batched_nuts.PooledStreaming()
fit = batched_nuts.warmup(logdensity, jobs, data=obs, schedule=schedule)
```

There are no windows. In every round, each trajectory that ends in any chain adds
its evidence (by default its NUTS-weighted position and gradient moments) to one set
of moments pooled about the common mean of all chains. The diagonal is fitted from
these moments with the diagonal policy's estimator and shrinkage. The same
trajectories update one shared step size: each reports the step size it used and
its acceptance statistic. The estimate is the step size at which mean acceptance
would meet `target_acceptance` if `1 - acceptance` grows with the square of the step
size, as it does for small leapfrog steps; at that step size it holds whatever the
exponent. A trajectory implies a step size at most four times its own, however
completely it was accepted: full acceptance would imply an infinite one, and the first
trajectories of chains that start far out are accepted in full. Older evidence is
down-weighted as more arrives: at any moment, the first
half of the evidence carries a quarter of the weight. Each chain installs the current
metric when its own trajectory ends, so a metric never changes inside a
trajectory.

While it warms up, each chain runs its own step size: an average of the `1 / step**2`
its own trajectories implied, in which the latest counts three quarters. A trajectory
rejected outright halves the chain's step size and one accepted in full raises it by a
factor 1.8, so a chain follows a step size that is wrong by a factor of 1,000 in either
direction within about twenty of its trajectories. The shared estimate pools the
evidence of the chains whose own step size is within a factor of four of the chains'
median. A chain elsewhere, for example one that is still in a place which needs a much
smaller step size, adds nothing until it is back, and keeps what it gave while inside:
one trajectory can take a chain out of that range and the next bring it back (at a
`target_acceptance` of 0.95, one rejected outright divides its step size by 3.9). The median takes only
finite values: a chain whose `1 / step**2` is infinite, because its first step size was
below about 1e-154 (in float32, 5e-20) as a step search leaves a chain that nothing
helps, is left out too. It keeps warming up at a step size of zero for good, so
`warmup` does not return; in `sample_batches` the other chains draw. A trajectory rejected
outright asks for less than half its own step size, whatever that is, so once a fifth
of the trajectories are rejected outright a mean over all chains falls without limit.
Step-size evidence from before the chains' median moved by a factor of four is dropped
as well: it says nothing about step sizes that far from its own.

Warmup stops for the pooled chains in the first round in which both estimates have
settled; they take the shared metric and step size and start sampling. So does a chain
that is not pooled because its own step size is larger: a step size smaller than its
own is safe. A chain whose own step size is less than a quarter of the shared one keeps
warming up with its own, and takes the shared values, unchanged, in the round in which
it no longer is. `warmup` returns when every chain has taken them; in `sample_batches`
the other chains' draws do not wait for it. Each estimate must have
stayed within a factor `tolerance` (default 1.1) of its own lagged value while its
evidence at least doubled, and two standard errors of each must lie within that
factor. An estimate that moves by that factor or more starts again: its evidence
count from the current clock and its lagged value from the estimate itself, so the
estimates of a transient are not held against the settled one.
For the metric the factor applies to the coordinate scales, the change up
to a common factor, which the step size absorbs. The standard errors treat the
chains as independent replicates: each chain keeps its own centered moments under
the same forgetting, and its variance contribution is centered at the current
pooled mean. The position/score estimator retains the covariance of their paired
contributions. These errors account for variation between chains without treating
successive observations within a chain as independent. Early on, an estimate can
barely change while still resting on a few
trajectories per chain; its standard error keeps warmup going. The evidence must also
have doubled in every chain that is pooled, not only in the pool: each chain notes how
many warmup transitions it has completed whenever an estimate moves, and warmup waits
until every such chain has at least doubled that count. With many chains the pooled evidence otherwise
doubles in each early round because more chains report, mostly from the short
trajectories that end first, and the estimates could look settled before some chains had
completed a single transition. Each count is kept on its estimate's own clock: the
metric's from the start of warmup, the step size's from when its evidence last began.
Step-size evidence dropped because the chains' median moved is not asked to double
again.

Each chain starts sampling in the round in which it takes the shared values. It begins
its first sampling transition from its current state and abandons a warmup trajectory
still in progress. The pooled chains do this together, in the round in which the
estimates settle. A chain left out until then does it in a later round of its own, so
chains can start sampling in different rounds. `warmup` waits for the last one and
returns one step size and one inverse mass for every job. `sample_batches` returns each
chain's draws from its own start on, and its `on_warmup` events give that round.
Warmup has no length limit: if the estimates never settle, it keeps going. In
`sample_batches`, `max_rounds` or closing the iterator ends it; `warmup` does not return.

`jitter` (default 0) gives each warmup trajectory its own log-normal step size about
the chain's own, with that standard deviation in the log step size. The estimate
attributes each acceptance statistic to the step size that produced it. Sampling
uses the shared estimate without jitter.

`synchronize` (default 0) instead gives the chains that are further along smaller
steps. When a chain's warmup trajectory ends, its next one uses the chain's own step
size times `exp(-synchronize * z)`. Here `z` is the chain's number of completed warmup
transitions, standardized over the warming chains and clipped to [-2, 2]. A smaller
step makes the next trajectory longer, so a chain that has completed more transitions
than the others completes its next one later, and the chains' counts draw together.
Their acceptance statistics still come from a spread of step sizes. `jitter` and
`synchronize` combine: the random factor multiplies the systematic one.

#### Partial centering

For a hierarchical model, `centering=Centering(groups, prior)` also learns how far to
center each effect, from all chains, online. The density then takes a chart as runtime
data: `logdensity(position, chart)`, or `logdensity(position, chart, data)`. In chart
`c` (an array of `groups.shape`), the effect coordinates are
`position[groups] = c * mu + z * exp(c * log_scale)`, where `c = 0` is noncentered and
`c = 1` centered. `prior(position)` returns each effect's prior location `mu` and log
scale, broadcastable to `groups.shape`, from the coordinates outside `groups`. The jobs
carry their starting chart in `Jobs.chart`, for example an initializer's, with their
positions and inverse masses in that chart:

```python
centering = batched_nuts.Centering(groups, prior)   # prior(q) -> (mu, log_scale)
schedule = batched_nuts.PooledStreaming(centering=centering)
jobs = jobs._replace(chart=start_chart)             # (num_jobs, *groups.shape)
fit = batched_nuts.warmup(logdensity, jobs, data=obs, schedule=schedule)
draws = batched_nuts.sample(logdensity, fit.jobs, 1000, data=obs)  # in fit.jobs.chart
```

Each trajectory end adds, per effect, the squared score of the noncentered effect, the
squared prior scale and the log prior scale to pooled means. The mean squared score is
`1 + lambda E[s**2]`, where `lambda` is the data's precision on the effect, whatever
chart the chains are in. The target chart is the share of the effect's spread that its
data explain, `lambda s**2 / (1 + lambda s**2)`, at a low prior scale `s`: `z_low`
(default 3.29) standard deviations of the log scale below its mean. A funnel whose
data say little about its effects so becomes noncentered, and precisely observed
effects centered. This is the rule of the moment initializer, so the sampler continues
the centering an initializer fitted with it. A chain moves to the pooled chart when
its trajectory ends: its position, log density and gradient are mapped exactly, with
no density evaluation. When the pooled chart moves, the pooled moments and metric of
the effect coordinates are rescaled with it. A change of the chart beyond
`log(tolerance)` keeps warmup going, like a change of the metric or step size.

`warmup` returns the frozen chart in `fit.jobs.chart`, the same for every chain. The
draws are in that chart; convert them to model coordinates with your own map. In
`sample_batches`, every record carries the chart of its position in `records.chart`.
A `Jobs.chart` without a `Centering` is passed to the density unchanged, with any
schedule.

A charted JAX module takes its chart as a dict with one entry per cell, and its log
density already contains the chart (the protocol is described in
`src/batched_nuts/charted.py`). `charted_module(module, prepared)` wraps it for this schedule. Its `density`,
`to_model` and `from_model` take the chart as one flat array, every cell's elements in
the module's `CELLS` order, each cell in its packed (column-major) order. Its
`centering` has the cells' coordinates as `groups` and their endpoints as `prior`,
and its `target` is the centering each cell's model is written in:

```python
model = batched_nuts.charted_module(module, module.prepare_data(**inputs))
schedule = batched_nuts.PooledStreaming(centering=model.centering)
jobs = jobs._replace(chart=np.broadcast_to(model.target, (num_jobs, model.target.size)))
fit = batched_nuts.warmup(model.density, jobs, schedule=schedule)
draws = batched_nuts.sample(model.density, fit.jobs, 1000)  # in fit.jobs.chart
```

Only cells whose location and log scale read no other cell are supported (level 1 in
`CELLS`), and the prepared data are constants of the wrapped functions.

Use it only for chains that start in one region. Pooled estimates assume that every
chain's evidence describes the same distribution. From dispersed starts on a
hierarchical model that is false: chains still stuck in a funnel neck can add their
evidence to the pool and freeze with the others. Check R-hat across chains.

The schedule requires one shared dataset (omit `Jobs.dataset`, or give every job the
same index), and every chain must run from the start (`warmup` needs `num_lanes` at
least the number of jobs). It needs a diagonal metric, the diagonal policy's default
memory, intervals, clocks, variance and `include_initial`, and `"mean"` or
`"symmetric"` acceptance. In `on_warmup` events, each chain reports `frozen` once, in
the round in which it took the shared estimates. That round can differ between chains.
The event's `stable` and `stability_range` give the pooled test that settled the
estimates, the same for every chain: the larger of the changes and of two standard
errors, compared with `log(tolerance)`. There are no window closures and no window
evidence. Branching is allowed: children start frozen.

## Correlated metrics

A job can carry a factor `L` of its inverse mass `L @ L.T`. With a Pathfinder
covariance of the form `diag(a) + B @ C @ B.T`, pass the diagonal variances, basis,
and symmetric core for each chain. The low-rank correction may have either sign.
The resulting covariance must be positive definite.

```python
from batched_nuts import MetricFactor, StructuredAdaptation

# a: (chains, dim), B: (chains, dim, rank), C: (chains, rank, rank)
factor = MetricFactor.from_low_rank(a, B, C)
jobs = jobs._replace(inverse_mass=factor)
policy = StructuredAdaptation(capacity=64, max_reflections=8, score="mean_product")
fit = batched_nuts.warmup(logdensity, jobs, data=data, structured=policy)
draws = batched_nuts.sample(logdensity, fit.jobs, num_draws=100, data=data)
```

`sample` takes the supplied factor directly. In `warmup` or `sample_batches` with
a schedule, a factor starts the first trajectory in the supplied frame and enables
structured adaptation. Passing `structured=policy` with ordinary diagonal jobs
also enables it. The fitted factor is carried through lane refill and frozen for
sampling. Positions and log densities are returned in the target's original coordinates.

At each metric-window boundary the chain fits three frames to the same uniform
reservoir of up to `capacity` completed NUTS proposals and their gradients.
One frame uses the supplied factor, one uses the original axes, and one learns
up to `max_reflections` Householder reflections. The reflection search examines
leading gradient directions among coordinates with large squared log-products.
Each frame fits an additional diagonal scale from position and gradient spread.

For a frame `L`, compute `u` per coordinate as the sample standard deviation of
`solve(L, position)` times that of `L.T @ gradient`. The default score averages
`u` across coordinates. Set `score="squared_log"` to minimize `sum(log(u)**2)`.
A window without a finite candidate score keeps the current metric. An adaptive
schedule permits stopping from its second fitting window when both the spread of
the active frame's diagonal scale corrections and the improvement in frame score
fall below its tolerance. The final window calibrates only the step size.

The retained evidence uses `2 * capacity * dim` floats per lane. The factor
stores two diagonal vectors, the reflection vectors, and a small triangular block.
The thin singular-value decomposition at a window boundary uses a matrix of shape
`(capacity, dim)`. The original diagonal policy keeps its streaming moment estimates.

Run `PYTHONPATH=src python benchmarks/structured_warmup.py` for a matched
correlated-Gaussian comparison of time to first draw, pooled effective sample
size and gradient cost. It uses independent chains to estimate the variance of
the pooled mean along the long axis of the Gaussian.

## The U-turn criterion

On a target that is close to an isotropic Gaussian, for example after whitening by a
Laplace or Pathfinder fit, every direction oscillates with the same leapfrog period.
At some step sizes the trajectory nearly returns to its start just when NUTS checks
for a U-turn. NUTS checks every balanced block of a subtree and the whole trajectory
after each doubling; Stan also checks each block of four or more leaves, and the
trajectory at each doubling, across its middle: the first half with the first leaf of
the second, and the second half with the last leaf of the first. That is the default
(`uturn="stan"`). The criterion of NumPyro and `blackjax.nuts` (`uturn="numpyro"`) lacks
the checks across the middle and can miss the U-turn: on a unit Gaussian in 12
dimensions with step size 0.874 (a leapfrog period of 6.95 steps), its trajectories take
31 leapfrog steps on average, against 5.1 with Stan's criterion, as with CmdStan 2.40.
At step size 0.8 both take 6.0. Dual averaging can settle at such a step size.

`step_jitter=j` on `sample` or `sample_batches` also multiplies the step size of every
sampling transition by its own factor, uniform in `[1 - j, 1 + j]`, as Stan's
`stepsize_jitter` does:

```python
draws = batched_nuts.sample(logdensity, fit.jobs, num_draws=250, data=data, step_jitter=0.2)
```

The factor comes from the transition's key, so the draws do not depend on the lane.
Warmup transitions are not jittered. The default 0 draws no extra random numbers. With
the NumPyro criterion on the same Gaussian, `step_jitter=0.2` gives 6.6 steps at 0.874
and 7.8 at 0.8: no blow-up, at the price of some steps where there was no resonance.

## What you provide, and what the package leaves out

- **Step size and mass matrix.** Every chain has a fixed step size and a fixed diagonal
  or structured inverse mass matrix during sampling. Supply them in `Jobs` or use the jobs returned
  by `warmup`. The benchmark uses `blackjax.window_adaptation` for its common start.
- **Positions are vectors.** Flatten a structured position yourself, for example with
  `jax.flatten_util.ravel_pytree`.
- **Starting positions.** Supply them in `Jobs`; the package does not compute them.
- **Keys.** Transition `t` of a chain uses the key `jax.random.fold_in(key, t)` exactly
  as `blackjax.nuts(...).step` would use it.
- **Memory.** The device holds the state of the lanes and a buffer for finished
  transitions (`buffer_size`, by default `max(1024, 4 * num_lanes)` draws). Whenever the
  buffer is full the draws move to NumPy arrays in host memory, so the number of chains
  and draws is not limited by device memory. The queue of waiting chains stays in host
  memory too.
- **Compilation.** The loop is compiled once per log density function and `max_depth`.
  Pass the same function object again to reuse it.

## What the tests show

`tests/test_blackjax.py` runs the same chains with `batched_nuts.sample` (with
`uturn="numpyro"`) and with `jax.vmap` over `blackjax.nuts`, given the same keys, on
three synthetic targets: normal distributions with scales from 0.1 to 3, Neal's funnel,
and logistic regressions on simulated data. The chains are chosen to behave very differently: trajectories from 1 to
255 leapfrog steps, U-turns, trajectories of the maximal length, and divergences. There
are fewer lanes than chains, so lanes take over new chains and new datasets on the way.

- **The trajectories are identical.** Every one of the 1,000 transitions has the same
  number of leapfrog steps, the same divergence flag and the same U-turn flag.
- **The draws are identical bit for bit** on the normal target, whose gradient is an
  elementwise expression. That test asserts exact equality.
- **On the other two targets the draws agree at least to rounding error**, and the test
  allows a relative difference of 1e-8. The reason is not in the sampler. The compiler
  behind JAX (XLA) may round a sum, or a multiplication followed by an addition,
  differently in two different programs, and gradients that contain sums pick that up
  in their last bit. Such a difference then grows slowly along a chain. On the CPU of
  the machine used for the benchmark below, the draws of these two targets are in fact
  also equal bit for bit. A funnel with 101 dimensions agrees to 5e-11 after 20
  transitions there, and on the GPU the logistic regressions of the benchmark agree to
  9e-15 after 200.

`tests/test_uturn.py` compares the default, Stan's U-turn criterion, with CmdStan 2.40
on a 12-dimensional unit Gaussian at fixed step sizes 0.8, 0.874 and 0.88: the shares of
trajectories with 3 and with 7 leapfrog steps agree within 0.03 (for example 0.488
against CmdStan's 0.485 at 0.874, where the NumPyro criterion averages 31 steps).
It also keeps every momentum of 96 chains on a funnel, reads Stan's rule literally from
them, and finds the same decision after each of 96,000 leapfrog steps.
`tests/test_refill.py` checks that the draws of a chain do not depend on the number of
lanes or on the size of the buffer, and `tests/test_distribution.py` checks the moments
of the draws on two normal targets.

```
pytest
```

## Benchmark

`benchmarks/benchmark.py` is a small simulation study: 64 simulated datasets for a
logistic regression (500 rows, 10 predictors), 4 chains each, 200 draws per chain. The
predictors of a dataset are correlated, weakly in some datasets and strongly in others,
so that the chains need between 7 and 114 leapfrog steps per draw on average (32 over
all chains). Every chain is first adapted with `blackjax.window_adaptation`; warm-up is
not timed. Then 64 chains run at a time.

Both samplers do the same useful work, the leapfrog steps of the trajectories. A gradient
evaluation is *useful* if it is one of those steps; the samplers differ in how many
gradient evaluations they pay for them.

| 256 chains, 64 at a time | gradient evaluations | useful | one CPU thread | GPU |
| --- | --- | --- | --- | --- |
| `jax.vmap` of `blackjax.nuts`, in batches of 64 chains | 5.6 million | 29% | 28 s | 8.3 s |
| `batched_nuts.sample`, the same batches of 64 chains | 4.8 million | 34% | 35 s | 8.2 s |
| `batched_nuts.sample`, 64 lanes, the other chains queued | 2.6 million | 64% | 19 s | 4.9 s |

Measured with JAX 0.12 and BlackJAX 1.7.1 in double precision, on one thread of an AMD
Ryzen 9 9950X and on an NVIDIA GeForce RTX 5060 Ti. Compilation is not included. The
counts are those of the CPU run; on the GPU the warm-up ends in slightly different states
and the useful shares are 29%, 35% and 66%. For the vmapped kernel the count is a lower
bound, see the script.

Read as follows.

- **With a queue** the lanes are busy most of the time. They are not busy all of the
  time because the queue runs dry at the end: the last, slowest chains finish alone.
  The longer the queue, the less this matters. With 1,024 chains for the same 64 lanes
  (`--datasets 256`), 95% of the gradient evaluations are useful, against 33% for the
  vmapped kernel, and the run takes 48 s instead of 91 s on the CPU.
- **Without a queue** (the same 64 chains in 64 lanes until all are done) batching by
  gradient evaluation gains little here. The posteriors differ, so a lane with an easy
  posterior finishes early and then idles until the hardest one is done.
- **One iteration costs more than one step of the vmapped kernel**: 0.47 ms against
  0.32 ms on the CPU and 0.11 ms against 0.09 ms on the GPU, for 64 lanes. The loop
  derives random numbers and draws a momentum in every lane in every iteration, whereas
  the vmapped kernel does that once per doubling or once per transition. With a log
  density as cheap as this one, that bookkeeping is a large part of an iteration; the
  more expensive the gradient, the less it matters.

```
python benchmarks/benchmark.py
```

## How it works

The sampling loop is in `src/batched_nuts/nuts.py`. The per-lane adaptation is in `warmup.py`.

- `_step` advances one lane by one leapfrog step and does the bookkeeping of NUTS for
  it without any Python control flow, so that `jax.vmap` turns it into the step of all
  lanes: progressive sampling within the current subtree, the U-turn checks of the
  balanced blocks of that subtree, and, when the subtree is complete, merging it into the
  trajectory and deciding whether the transition ends.
- `_loop` repeats that step for all lanes in a `jax.lax.while_loop` and appends the
  finished transitions to the buffer. It returns to Python when all chains are done,
  when the buffer is full, or when a lane is idle while chains are waiting.
- `sample` is the Python loop around it. It moves finished draws to host memory and
  hands waiting chains to idle lanes (`_refill`).

## Related work

- M. D. Hoffman and A. Gelman, "The No-U-Turn Sampler", JMLR 15, 2014.
- [BlackJAX](https://github.com/blackjax-devs/blackjax), whose NUTS transition this
  package follows, and [NumPyro](https://github.com/pyro-ppl/numpyro), from which the
  iterative form of NUTS and its U-turn checks come.
- [Stan](https://github.com/stan-dev/stan), whose U-turn criterion
  (`src/stan/mcmc/hmc/nuts/base_nuts.hpp`) the default `uturn="stan"` follows, and whose
  `stepsize_jitter` `step_jitter` mirrors.
- A. Radul, B. Patton, D. Maclaurin, M. D. Hoffman and R. A. Saurous, "Automatically
  Batching Control-Intensive Programs for Modern Accelerators", MLSys 2020
  ([arXiv:1910.11141](https://arxiv.org/abs/1910.11141)), solve the same problem for
  NUTS in general: a compiler transformation that tracks a program point for every
  member of a batch. This package does it by hand for one algorithm.

## Pooled draws during a run

Use `sample_batches` to keep every chain sampling until a common deadline or
gradient budget. Each job occupies one lane. With a warmup schedule, a chain can
emit samples as soon as its own metric and step size freeze. With fitted jobs,
omit the schedule. The first completed draw is returned immediately and subsequent
draws are transferred to host memory in bounded batches.

```python
from batched_nuts import AdaptiveWindows, sample_batches

for batch in sample_batches(logdensity, jobs, schedule=AdaptiveWindows(),
                            buffer_size=1024, max_rounds=50_000):
    q = batch.records.position
    chain = batch.records.job
    completed_at = batch.completion_rounds
    # Consume q here. Keeping a running sum and count uses fixed host memory.
```

`max_rounds` counts parallel leapfrog rounds from the start of warmup. The one
batched evaluation of the starting positions precedes round one. Omit the
limit to consume the iterator for as long as needed. `rounds_per_batch` can
bound the intervals between yields, including empty warmup checkpoints.
`buffer_size` must accommodate one simultaneous draw from every lane.
Device storage scales with lane count, parameter dimension, tree-depth limit
and buffer capacity, independently of how long the iterator runs.
If adaptive warmup exhausts its windows for a chain, the batch reports its ID
in `failed_jobs` once. The remaining chains continue sampling. If every chain
exhausts its windows, the stream ends after the last failure report.

### Warmup events

Pass a host callback to observe a chain before its first draw. This example
records when each chain finishes warmup while counting the draws received.

```python
freeze_rounds = {}

def record_warmup(events):
    for event in events:
        if event.frozen:
            freeze_rounds[event.job] = event.round

draw_count = 0
for batch in sample_batches(logdensity, jobs, schedule=AdaptiveWindows(),
                            on_warmup=record_warmup, max_rounds=50_000):
    draw_count += len(batch.records.job)
```

Under every schedule, chains can freeze in different rounds, so keep the rounds by job,
as here. A chain in `freeze_rounds` already draws while others are still warming up.

The callback receives a tuple of up to 64 `WarmupEvent` records from one
leapfrog round, in job order. It runs synchronously as the iterator advances,
before the draw batch for that round is yielded. Callback exceptions propagate
to the caller. Draw order, batch boundaries and the first draw round are the
same with diagnostics enabled or disabled. A run with fitted jobs skips warmup.

- `job` and `window` are zero-based. `round` counts leapfrogs from the start
  of the run. One record covers all events for that job in that round.
  `divergent` marks a divergent warmup transition, including one before the
  first window closes. `window_closed` marks the last transition in the window.
  `frozen` marks the end of this chain's warmup and `failed` marks exhaustion.
- `num_evaluations`, `num_transitions` and `num_divergences` count work in
  this window through the event. At an adaptive metric-window close,
  `stable` gives the stopping decision once a comparison is possible.
  For a diagonal comparison, `stability_range` gives the actual range compared
  with `log(schedule.tolerance)`. An attempted nonfinite comparison preserves
  its nonfinite range and gives `stable=False`. The first window has no previous
  shape, and fixed windows and final calibration have no stability test. Fields
  for inapplicable comparisons are `None`.
- At an adaptive diagonal window close, `evidence_source` names the trajectory
  evidence used by the stopping monitor. Pass `include_window_evidence=True`
  to receive its `WindowEvidence` before reset, including the first window.
  It holds the weight and the coordinatewise means and variances of positions
  and gradients. Other events have `evidence=None`. Each event records
  `evidence_requested`; when archiving a run, save the options and last
  processed round as well, including for runs that produced no events.

The default path allocates no event buffer and transfers no diagnostics.
Summary callbacks carry scalars per lane. Requesting moments additionally
uses per-lane storage proportional to the parameter dimension and transfers
only closing window rows, in bounded groups. The sampler retains no event history.

### Branch from a warmed chain

Pass `branching` to widen a running stream. The jobs supplied at startup are
the original chains. A child starts a new trajectory on its parent's dataset,
with the parent's frozen step size and inverse mass and a fresh random key.
The parent continues its current trajectory. Each subsequent gradient round
advances the wider batch together.

This example starts two children after at least two original chains on the same
dataset have frozen and supplied a post-warmup draw. A caller tracking mixing,
time remaining or measured gradient latency can return an empty sequence until
its own criteria are met.

```python
from batched_nuts import AdaptiveWindows, Branch, Branching, sample_batches

def choose_children(batch, parents, room):
    available = [p for p in parents if p.draw_round is not None]
    by_dataset = {}
    for p in available:
        group = by_dataset.setdefault(p.dataset, [])
        group.append(p)
        if len(group) == 2:
            return [Branch(parent.job, parent.draw_round) for parent in group[:room]]
    return []

branch_key = jax.random.key(37)
policy = Branching(key=branch_key, ready_target=2,
                   max_chains=len(jobs.position) + 2, choose=choose_children)
for batch in sample_batches(logdensity, jobs, data=data, schedule=AdaptiveWindows(),
                            branching=policy, rounds_per_batch=50, max_rounds=50_000):
    for origin in batch.branches:
        print(origin.job, origin.parent, origin.source_round, origin.admission_round)
```

Supply a separate `branch_key` from the random keys used for the original jobs.
Child IDs follow the original job IDs in admission order. Child `j` uses
`jax.random.fold_in(branch_key, j)`. Each `BranchOrigin` records the dataset,
whether the source was a warmup endpoint, and the number of discarded child
transitions. The first retained child transition has draw number zero and its
actual completion round on the original stream clock.

Set `warmup_history=h` to keep the last `h` completed warmup transition
positions per original chain in a bounded device buffer. The sampler copies these
points to the host when the parent freezes. `p.warmup_rounds` lists the rounds in
which they completed, oldest first, and the callback can start a child from one:

```python
def choose_warmup_endpoints(batch, parents, room):
    available = [p for p in parents if p.warmup_rounds]
    return [Branch(p.job, p.warmup_rounds[-1], settle=20) for p in available[:room]]
```

`FixedWindows` and `AdaptiveWindows` freeze a chain at the end of a transition, so the
last round is the freeze. `PooledStreaming` can freeze a chain part way through a
trajectory. Its last completed transition is then earlier, and a chain that had not
completed one offers no rounds: `p.warmup_rounds` is empty. With a `Centering`, the
child starts from the same model point in the parent's frozen chart.

Choose the settling period explicitly for a warmup source. The child runs its first
`settle` completed transitions with the inherited tuning before contributing draws. The
source position itself contributes no extra draw. With the default history size of
zero, only the most recent retained draw per eligible parent is available.

The callback receives a draw batch, eligible parents and the remaining capacity
at freezes, buffer flushes and round checkpoints. It may decline repeatedly or
request several children from the same source. The readiness threshold counts
original chains separately for each dataset. Children share their parent's
history, so they do not provide independent starting points for diagnosing
mixing. Failed chains cannot become parents. Fitted jobs supplied without a
warmup schedule count as ready at startup. At the global round limit the
sampler returns the last records and stops admitting children.

Early gradient calls use the initial width. Each distinct wider shape can incur
a compilation cost. An explicit draw buffer must hold `max_chains` simultaneous
records. Without an explicit size, the buffer grows if the actual width
outgrows it. `lower_sample_batches(..., branching=policy)` inspects the actual
startup and first round at the initial width, including optional history storage.
It never calls the admission policy. Omitting `branching` uses the usual
fixed-width `DrawBatch` stream.

### Inspect the stream before sampling

`lower_sample_batches` accepts the same density, jobs and keyword arguments as
`sample_batches`. It traces startup and the first round loop on abstract sampler
state. You can inspect the compiler input or compile either stage without running
a chain or allocating its trajectory and draw buffers.

```python
from batched_nuts import AdaptiveWindows, lower_sample_batches

plans = lower_sample_batches(logdensity, jobs, schedule=AdaptiveWindows(),
                             buffer_size=1024, max_rounds=50_000)
for stage, program in plans._asdict().items():
    memory = program.compile().memory_analysis()
    if memory is not None:
        print(stage, "planned peak bytes", memory.peak_memory_in_bytes)
```

`plans.startup` initializes the chains. With a warmup schedule, `plans.round`
advances warming and sampling chains together. With fitted jobs it advances
sampling alone. Each is a JAX `Lowered` object with `as_text()` for inspection.
With scheduled warmup, passing `on_warmup` selects the event-producing program.
Inspection never calls the callback. At `max_rounds=0` the stream needs neither
program and the function returns `None`. Memory analysis depends on the compiler
and backend. Its byte counts
describe the compiler's plan. Measuring physical device residency requires
observing a running process. When JAX automatically partitions a dataset across a
device mesh, inspection compiles startup to obtain the layouts for the round
loop. The sampler still runs only when you advance `sample_batches`.

## License

MIT
