# Changelog

## 0.1.29

`CheckedDensity(evaluate)` accepts a log density, gradient and signed 32-bit
check code from a single evaluation. A positive code raises `DensityCheckError`
before the affected batch reaches the caller. Its `failures` identify each job's
first failing code, phase and round, including rejected proposals, warmup
without draws and child initialization. Scalar densities keep their existing
sampling behavior.

## 0.1.28

Gradient rounds are faster with Stan's U-turn criterion, the default since 0.1.19. That
release had made rounds of a cheap log density 11 to 29% slower on a GPU, because the
checks across the middle of each block repeated most of their arithmetic for every stored
leaf in every round. One of the two is now made once, when the second half of the block
starts, and the other shares the sums of the check of that half. On a normal distribution
with 1,000 coordinates (NVIDIA RTX 5060 Ti, warmup, maximum depth 10, milliseconds per
round of all chains, mean of two runs, and the difference from 0.1.3):

| precision | chains | 0.1.3 | 0.1.27 | 0.1.28 |
|---|---|---|---|---|
| double | 64 | 0.424 | 0.548 (+29%) | 0.457 (+8%) |
| | 256 | 1.495 | 1.823 (+22%) | 1.603 (+7%) |
| single | 64 | 0.098 | 0.110 (+13%) | 0.097 (0%) |
| | 256 | 0.337 | 0.375 (+11%) | 0.365 (+8%) |

What remains is the cost of Stan's extra checks. The gradient of this target costs next to
nothing, so a model with a costlier gradient loses and regains a smaller share.

The draws do not change. They were equal bit for bit to those of 0.1.27 on a CPU and, with
XLA's autotuning off and its deterministic operations on, on the GPU. Without those two
settings, runs of one version on a GPU can differ in the last bits, as before.

## 0.1.27

Children started from a warmup transition (`Branching(warmup_history=h)`) now start where
and when their source did. Three things were wrong with `PooledStreaming`, which can
freeze a chain part way through a trajectory:

- `Parent.warmup_rounds` and `BranchOrigin.source_round` were counted back from the
  freeze, as if it ended the last completed transition. Each was late by the length of
  the abandoned part: a first transition of 7 leapfrogs could be listed at round 12.
  They are now the rounds in which the transitions completed.
- A chain that froze before completing a warmup transition ended the stream with an
  `IndexError`. It now has `warmup_rounds == ()`, so a `choose` function that takes
  `p.warmup_rounds[-1]` must check for that.
- With a `Centering`, a child took its source's coordinates as they were, but in the
  parent's frozen chart, which is another model point. On a normal distribution around
  10 that learned to be noncentered, the child of a source at 9.06 started at 19.06. The
  coordinates are now converted to the frozen chart. The history keeps a chart for each
  saved position, only when a `Centering` is used.

`FixedWindows` and `AdaptiveWindows` freeze a chain at the end of a transition, so their
rounds were right and do not change. The draws of the original chains do not change under
any schedule, nor do children started from a retained draw.

Every sampler now refuses a step size that is zero, negative, infinite or NaN, in the
dtype it integrates with, and `jobs.step_size` of the wrong shape. Only warmup checked
this. With fitted jobs, `sample` and `sample_batches` accepted a step size of zero and
returned the starting position as every draw, at an acceptance rate of one and without a
divergence. The check also applies to a request for no draws or no rounds.

The guide and the docstrings now say that each chain ends its warmup in its own round, as
it has since 0.1.23. Parts of them still said that all chains start sampling together.

## 0.1.26

`PooledStreaming` warmup ends when the chains often leave the range of step sizes that
is pooled. A chain whose own step size is more than a factor of four from the chains'
median adds no evidence to the shared step size. Until now it also took the evidence it
had given with it, while the step-size clock kept counting that evidence. The clock asks
for the evidence to double after the step size last moved, so once most of it had been
dropped, the step size had to hold for far longer than the pool kept. At a
`target_acceptance` of 0.95 one trajectory rejected outright divides a chain's own step
size by 3.9, which takes it out of the range, so chains left often. On a 3-dimensional
Cauchy (Student-t with one degree of freedom) with 8 chains no chain stopped warming up
in 30,000 rounds. On a 65-coordinate model with two random walks in another package's
port of this rule, 99.5% of 362,272 reports had been dropped and no chain stopped.

A chain that leaves the range now keeps what it gave while inside, and adds nothing
until it is back; all step-size evidence is still dropped when the chains' median moves
by a factor of four. On the 3-dimensional Cauchy every chain now stops within 480 to
3,188 rounds (seeds 0 to 11).

Over 48 runs with 16 chains and a fixed metric, warmup had not ended after 150,000 rounds
in 7 and now ends in all. Of the other 41 it ends in the same round in 13, earlier in 14
and later in 14; 11 of the later ones are funnels, 8 of them the steeper one, where the
step size a chain needs differs most between the neck and the mouth. There one early
stop sampled at a mean acceptance of 0.12 with 85% of its transitions divergent; that
run now stops after 83,293 rounds and samples at 0.75 with 0.9% divergent. Rounds until
every chain stopped, and the mean acceptance of the draws after it (6 seeds each):

| distribution (16 chains) | target acceptance | rounds before | now | acceptance before | now |
|---|---|---|---|---|---|
| funnel, 31 coordinates, scale `exp(q0)` | 0.8 | 137 to 6,717 | 137 to 6,717 | 0.82 to 0.86 | 0.82 to 0.86 |
| | 0.95 | 677 to 2,147 | 677 to 15,524 | 0.95 to 0.96 | 0.95 to 0.96 |
| funnel, 31 coordinates, scale `exp(1.5 q0)` | 0.8 | 837 to 11,933 | 837 to 83,293 | 0.12 to 0.87 | 0.75 to 0.86 |
| | 0.95 | 1,653 to 21,710 | 940 to 86,474 | 0.92 to 0.94 | 0.92 to 0.96 |
| Student-t, 1 degree of freedom, 11 coordinates | 0.8 | 25,082 to 61,305 | 25,082 to 121,840 | 0.18 to 0.26 | 0.18 to 0.26 |
| | 0.95 | none ended | 463 to 6,693 | | 0.88 to 0.96 |
| Student-t, 2 degrees of freedom, 11 coordinates | 0.8 | 987 to 118,886, one not ended | 474 to 4,684 | 0.66 to 0.72 | 0.62 to 0.73 |
| | 0.95 | 554 to 10,693 | 333 to 1,090 | 0.95 to 0.97 | 0.94 to 0.95 |

Divergent transitions are as before except in the steeper funnel at 0.8 (before 0 to
85%, now 0 to 0.9%). Each chain started from a draw of the target, at a step size of
0.3, with a maximum tree depth of 8; 150,000 rounds at most.

`_drop_step_evidence(fit, restart)` no longer takes the chains that leave.

## 0.1.25

`PooledStreaming` warmup ends for the other chains when one chain enters with a step
size so small that its own `1 / step**2` is infinite: below about 1e-154, or 5e-20 in
float32. A step search can leave a chain that nothing helps at such a step size, for
example by halving it down to about 1e-250. The median of the chains' own step sizes,
which says whose evidence is pooled, was then infinite in every lane: no chain agreed
with it, none fed the pool, and no chain stopped warming up or kept a draw (8 chains on
a 6-dimensional Gaussian: none in 3,000 rounds). The median now takes only finite
values. That chain is left out and keeps warming up at a step size of zero, while the
others stop together and keep draws (there in round 108, as when that chain starts at
their step size). `warmup` returns only when every chain has stopped, so it does not
return with such a chain; `sample_batches` delivers the others' draws. When every
chain's value is finite nothing changes: such a run gives the same draws as 0.1.24, bit
for bit.

## 0.1.24

`PooledStreaming` warmup ends when the chains' median step size moves late in warmup.
Warmup waits until each pooled chain has at least doubled the warmup transitions it had
completed when an estimate last moved. When the chains' median own step size moves by a
factor of four, the step-size evidence is dropped and its evidence clock starts again
from zero, but each chain's count still ran from the start of warmup: a restart after a
chain's thousandth transition asked it for a thousand more. When the chains' own step
sizes wander, as with few chains and noisy acceptance statistics, another restart came
first, and warmup did not end. Now each chain's count for the step size (and, with a
`Centering`, the chart) runs from its completed transitions when the step-size evidence
last began. Its count for the metric still runs from the start of warmup, as the
metric's evidence clock does. Without such a restart nothing changes.

Such restarts also happen early in warmup, whenever the chains' own step sizes start a
factor of four or more from where they settle; there warmup now stops sooner. On a
6-dimensional Gaussian with the metric adapted, 32 chains and a first step size about
ten times too small (6 seeds), warmup stopped after 98 to 178 gradient rounds and now
after 89 to 127. The step size is 0.94 to 1.02 (before 0.95 to 1.02) and the sampling
acceptance 0.80 to 0.82 (unchanged), while the spread of the metric's errors in the
log coordinate scales is 0.018 to 0.046 (before 0.011 to 0.016). In three of the six,
1 to 3 chains whose own step size had just fallen below a quarter of the shared one took
the shared values 1 to 5 rounds after the others; before, all chains stopped together.

On a stand-in for NUTS trajectories with three chains (acceptance `0.8^((step /
best)^2)` plus normal noise with standard deviation 0.2, clamped to [0, 1]; 1% of
trajectories rejected outright; lengths uniform in 1 to `2^depth - 1` leapfrog steps),
0.1.23 had not ended warmup after 20,000 rounds with trajectory ends, about 8,600
transitions a chain. In 14,859 of those rounds every other test of the stop passed.
Now warmup ends after 24 to 27 transitions a chain. Over 60 random stand-in cases (2 to
16 chains, noise standard deviation 0 to 0.2), warmup ends in the same round as before
in 39, earlier in 21 and later in none. The longest went from 4,051 rounds to 36: 2
chains, about 2,100 transitions each before and 20 now. The final step size is as close
to the stand-in's `best` as before: the median absolute log ratio is 0.04 in both, the
largest 0.28 in both.

`StreamFit.own_since` is replaced by `own_metric_since` and `own_step_since`, with
`own_start`, the chain's completed transitions when the step-size evidence last began.

## 0.1.23

`PooledStreaming` follows a wrong first step size within tens of transitions, and chains
that need another step size no longer hold up or mislead the others. Until now every
warming chain used the one pooled step size, a mean of the `1 / step**2` that the
trajectories implied. Two examples, each with the metric fixed, 16 chains and 3 seeds:

- A first step size 1,000 times too small, on a 50-dimensional Gaussian with the chains
  in place. The pooled mean climbs only in proportion to its evidence clock. 0.1.21
  stopped after 86 to 209 transitions a chain. 0.1.22, in which a trajectory implies at
  most four times its own step size, stopped after 2,120 to 2,251 (1.04 to 1.08 million
  gradients). Now 24 to 34 transitions (16,512 to 18,464 gradients). From a first step
  size 100 times too large: 14 to 25 transitions.
- Some chains start in a place that needs a step size 100 times smaller: a
  20-dimensional standard normal whose other coordinates are 100 times narrower where
  the first is below -3. A trajectory rejected outright asks for 0.45 times its own step
  size, whatever that is, and ends after one leapfrog step, so such a chain reports far
  more often than the others. In 0.1.22, with one such chain the others warmed up for
  719 to 2,958 transitions each (none: 5 to 12); with four, for 6,531 to 7,981 (1.3 to
  1.5 million gradients); with eight, two of the three seeds stopped at the narrow
  part's step size, 0.008 instead of 0.74. Now the others stop after 2 to 10 transitions
  in every one of these cases, at a step size of 0.74 to 0.81 (none in the narrow part:
  0.75 to 0.78); the chains from the narrow part take the same step size after 14 to
  166 transitions, and all chains together spend 1,459 to 12,961 gradients.
  When most chains start in the narrow part, the pool is theirs. With 9 or 12 of the 16
  there, one seed of three still stops at the narrow part's step size, after 18 to 44
  transitions a chain. The other seeds, and all three with 15 of 16 there, stop at 0.74
  to 0.76 after 166 to 650 transitions a chain, when those chains have left it.

Three changes:

- Each warming chain runs its own step size: an average of the `1 / step**2` its own
  trajectories implied, in which the latest counts three quarters. A trajectory rejected
  outright halves the chain's step size, one accepted in full raises it by a factor 1.8.
- The pooled step size and metric take the evidence of the chains whose own step size is
  within a factor of four of the chains' median. A chain that leaves this range takes
  its step-size evidence with it, and step-size evidence from before the median moved by
  a factor of four is dropped.
- Warmup ends for the pooled chains when the pooled estimates have settled, and for a
  chain whose own step size is larger than theirs: a step size smaller than its own is
  safe. A chain whose own step size is less than a quarter of the shared one keeps
  warming up with its own, and takes the shared step size and metric, unchanged, in the
  round in which it no longer is. In `sample_batches` the other chains' draws do not
  wait for it. `warmup` returns when every chain has taken the shared values, so it does
  not return while a chain stays where it needs a much smaller step size.

What else changes for a caller:

- `num_transitions`, `num_evaluations` and the freeze rounds of `on_warmup` events can
  differ between chains. They are equal when every chain was pooled.
- `jitter` and `synchronize` now scale the chain's own step size, not the pooled one.
- With the chains in place and a suitable first step size, warmup on the first example
  stops after 2 to 6 transitions a chain (before 2 to 8), at a step size of 0.335 to
  0.377 (before 0.356 to 0.370): a chain's own step size moves by up to a factor 1.8
  from one trajectory to the next, so the pooled evidence is spread over more step
  sizes. In the second example without a chain in the narrow part, 0 to 6 warmup
  transitions were divergent (before 1 to 3).
- With 1,024 chains in place on the first example (3 seeds): with the metric fixed, up
  to 75 warmup transitions of a run were divergent (before none). With the metric
  adapted as well, warmup stops after 7 to 24 transitions a chain (before 2 to 12), a
  median of 132 gradients a chain (before 86), at a step size of 0.6185 to 0.6240
  (before 0.6012 to 0.6184).

## 0.1.22

`PooledStreaming` no longer needs the chains to start near the posterior. On a
50-dimensional Gaussian with the metric fixed and 16 chains started up to eight
standard deviations out, warmup stopped after 34,000 transitions a chain and 12.7
million gradients; from starts near the target it took 2 to 18 transitions (12 seeds).
From the far starts it now stops after 12 to 38 transitions a chain (12 seeds) at the
same step size, with at most 26 divergent transitions instead of 5,404. Two changes:

- A trajectory implies a step size at most four times its own. A trajectory accepted
  in full implied an infinite one, and the first trajectories of chains that start far
  out are accepted in full: the pooled step size went from 0.38 to 1.6e7 and needed
  about 300 transitions a chain, nearly all divergent, to return. Once the chains are
  in place the cap lowers the step size by 0.15% on that example.
- An estimate that moves by the tolerance or more restarts its lagged value from
  itself, as it already restarted its evidence count. The lagged value averaged the
  estimate over the whole evidence clock, so the estimates of the transient were held
  against the settled one: the step size was within 4% of its final value after 1,000
  transitions a chain, and the test first passed after 34,000. This applies to the
  step size, the metric and the pooled centering.

The second change also ends warmup earlier from starts near the target when the metric
is adapted: on that example after 3 to 20 transitions a chain instead of 17 to 46 (12
seeds). The errors of the metric's log coordinate scales then have a standard deviation
of at most 0.036 over the 50 coordinates (before at most 0.010), so two of them stay
inside the tolerance of 1.1. The kept draws take the same 7 leapfrog steps each; their
mean acceptance lies between 0.775 and 0.846 instead of 0.790 and 0.819. With the metric
fixed the stop is unchanged (2 to 17 transitions, before 2 to 18). The forgetting
schedule, tolerance, standard errors and per-chain evidence-doubling condition are
unchanged. Sampling transition kernels are unchanged.

## 0.1.21

`PooledStreaming` requires at least two chains, rejected before device setup rather
than waiting forever for a finite cluster standard error. Excluded zero-weight
observations contribute nothing even when their moments are NaN or infinite.

Pooled warmup now retains each chain's centered moments under the same forgetting
as the pooled estimates. Its uncertainty uses each chain's variance contribution
about the current pooled mean, rather than accumulated distances from previous
means. The position/score metric's uncertainty retains their paired covariance;
proportional scores therefore cancel in the variance ratio. These corrections can
change when pooled warmup stops. The estimator, forgetting schedule, tolerance and
per-chain evidence-doubling condition are unchanged. Each lane stores one additional
position/gradient-sized array for its moments. Sampling transition kernels are unchanged.

## 0.1.20

`sample` returns empty host arrays immediately when the draw count or job count is
zero, without evaluating the density or preparing device data and buffers. Previously
a zero draw count still started transitions and eventually failed while collecting
draws into an empty result. A nonpositive explicit `num_lanes` now raises `ValueError`
instead of allowing a nonempty queue with zero lanes to loop forever. Draw counts must
be nonnegative integers fitting in int32, and `max_depth` must be between 1 and 30,
matching the depth range already required by streaming and warmup. Invalid counts and
depths are rejected before allocation or compilation. Sampling kernels are unchanged.

Explicit `Jobs.dataset` indices are validated before conversion to int32 or device
gathers. All entry points now reject fractional, overflowing, incorrectly shaped or
out-of-bounds indices instead of silently truncating, wrapping or clipping them and
sampling another dataset. Every indexed data leaf must have a leading dataset axis.
Valid negative indices retain their usual indexing meaning, and omitting `dataset`
still shares the entire data tree.

## 0.1.19

**The default U-turn criterion is now Stan's**, so default draws change. Besides the
checks of every balanced block of a subtree and of the whole trajectory, each block of
four or more leaves, and the trajectory at each doubling, is also checked across its
middle: its first half with the first leaf of its second half, and its second half with
the last leaf of its first half. The end velocities are compared with the sum of all
momenta. The criterion of NumPyro and `blackjax.nuts` lacks the checks across the middle
and can miss the U-turn on targets close to an isotropic Gaussian, such as those
whitened by a Laplace or Pathfinder fit. On a unit Gaussian in 12 dimensions at step
size 0.874 it averages 31 leapfrog steps per transition, against 5.1 with Stan's, as with
CmdStan 2.40. `sample`, `sample_batches`, `lower_sample_batches` and `warmup` take
`uturn="numpyro"` for the previous transitions, which with the same keys remain those of
`blackjax.nuts`.

`PooledStreaming` warmup no longer stops before the evidence has doubled in every chain,
not only in the pool. Each chain notes its completed warmup transitions whenever an
estimate moves, and warmup waits until every warming chain has at least doubled that
count. With many chains the pooled evidence doubled in each early round because more
chains reported, mostly from the short trajectories that end first, and warmup could stop
before some chains had completed a single transition, with too large a step size: 0.84
instead of 0.61 on a 9-dimensional posterior at 1,024 chains, with divergences during
sampling. It now stops at 0.60 to 0.62 for 16 to 1,024 chains. There is no new
parameter.

`sample`, `sample_batches` and `lower_sample_batches` take `step_jitter`. With `j > 0`,
every sampling transition multiplies the chain's step size by its own factor, uniform in
`[1 - j, 1 + j]` (as Stan's `stepsize_jitter`), drawn from the transition's key, so the
draws stay independent of the lane. Warmup transitions are not jittered. The default 0
draws no extra random numbers.

## 0.1.18

Documentation only: `charted_module` and its module protocol are described without
naming a particular generator of such modules. No behaviour changes.

## 0.1.17

`charted_module(module, prepared)` wraps a charted JAX module (one whose functions take
the partial centering of its cells as runtime data; see `charted.py`) for
`PooledStreaming(centering=...)`. Such a module takes its chart as a dict with one
entry per cell. The wrapper's `density`, `to_model` and `from_model` take it as one flat
array, every cell's elements in `CELLS` order and each cell in its packed
(column-major) order. Its `centering` has the cells' coordinates as `groups` and their
`endpoints` as `prior`, and its `target` is the centering each cell's model is written
in. Cells whose location or log scale reads another cell (level above 1) are refused.
Nothing else changes.

## 0.1.16

Removed `hierarchical_start`, `HierarchicalStart`, `GroupedDensity` and `GroupFactor`
(added in 0.1.8 and 0.1.9). They fitted the population by Laplace's formula and a
damped Newton method, which takes Hessians of a marginal that already contains each
group's Hessian, so derivatives of the log density above first order. The package
now uses first derivatives only. Supply starting positions in `Jobs`.

## 0.1.15

Densities can take a chart as runtime data: `Jobs.chart` gives each chain one, and
the density is called as `logdensity(position, chart)`, or `logdensity(position,
chart, data)` with data. Records of `sample_batches` then carry `records.chart`.
`Jobs` and `Record` gain the field `chart`, `None` by default; code that iterates over
their fields should skip it, as it would an absent `Jobs.dataset`.

`PooledStreaming(centering=Centering(groups, prior))` learns the partial centering of
location-scale effects online from all chains. In chart `c` an effect coordinate is
`c * mu + z * exp(c * log_scale)`, with `prior(position) -> (mu, log_scale)` read from
the population coordinates. The target chart is the moment initializer's: the share of
the effect's spread its data explain, at a prior scale 3.29 standard deviations of
the log scale below its mean, with the data's precision estimated from the mean
squared score of the noncentered effect. Chains move to the pooled chart at their
trajectory ends without a density evaluation, the pooled metric moves with it, and
warmup returns the frozen chart in `jobs.chart`.

`PooledStreaming` installs lane 0's pooled step size, metric and chart in every lane,
and every lane follows lane 0's stopping decision. On some CPUs the lanes rounded the
shared estimates differently in the last bit, so the frozen step sizes of 0.1.13 could
differ by one ulp between chains. Without a chart, `PooledStreaming` still takes the
trajectories of 0.1.14, but its floating-point results can differ in the last bits,
even where the lanes agreed. On one CPU checked, the frozen step size moved by one ulp
and the metric by at most 1e-15 relative, with the same freeze round and the same tree
depth, step count and divergence flag for every draw. The default schedule's output is
unchanged.

## 0.1.14

`PooledStreaming(synchronize=...)` gives warmup trajectories of chains that have
completed more warmup transitions than the others smaller step sizes: the shared
step size times `exp(-synchronize * z)`, with `z` the chain's completed-transition
count standardized over the warming chains and clipped to [-2, 2]. It defaults to 0,
which leaves the output unchanged.

## 0.1.13

`PooledStreaming()` shares one warmup among all chains on one dataset, for
chains that start in one region, for example from an initializer's handoff.
It has no windows and no length or count limit. Every round, the trajectories
that end in any chain update one diagonal metric, from position and gradient
moments pooled about the common mean, and one step size, from each
trajectory's acceptance at the step size it used. Each chain installs the
estimates when its own trajectory ends. Warmup stops in the first round in
which both estimates have stayed within `tolerance` of their lagged values
while their evidence doubled and their standard errors, with chains as
independent clusters, are within it too. In that round every chain installs
the final estimates and starts sampling; a warmup trajectory still in progress
is abandoned. `jitter` gives warmup trajectories log-normal step sizes about
the shared one.

`PooledStreaming` replaces `AdaptiveWindows(pooled=True)` of 0.1.11 and 0.1.12,
which is removed: passing `pooled` now raises `TypeError`. Other schedules and
their output are unchanged.

## 0.1.12

Pooled metric windows take the per-coordinate median of the chains' own window
diagonals instead of pooling their variances. In 0.1.11 a few chains stuck in a
bad region dominated the pooled variances, so from dispersed starts on a
hierarchical model the pooled stability test could fail window after window.
The pool is now computed once per closing round across the batch, and each chain
installs it when its next trajectory ends. The README now says when pooled
windows suit a run: chains that start near the posterior.

## 0.1.11

`AdaptiveWindows(pooled=True)` shares metric windows across chains on one
dataset. A window closes once every chain has spent its budget; the diagonal and
the stability test use the chains' within-chain window moments pooled together,
and each chain installs the result when its current trajectory ends. The final
step-size window stays per chain. The default `pooled=False` leaves warmup and
streams unchanged.

## 0.1.10

Sampling and warmup accept a single runtime dataset in `data` when
`Jobs.dataset` is omitted. Indexed calls also share one row when every job
selects it. The observation buffer for these calls stays the same size as
the number of active chains grows, including when a stream branches.

## 0.1.9

`hierarchical_start` accepts two ordered `GroupFactor` declarations with a
`GroupedDensity` for crossed or nested normal random effects. The first
factor is integrated by level, then the second is reconstructed using the
curvature of its marginal. Population fits, chain positions and a diagonal
inverse mass are returned through the existing interface.

## 0.1.8

Added `hierarchical_start` for models with population-level parameters and a few
effects per group. It fits the population-level parameters on their marginal
distribution, updates each chain's population values on that marginal by slice
sampling, draws each group's effects from their conditional distribution, and
returns starting positions with a diagonal inverse mass for `Jobs`.

## 0.1.7

Streaming runs can admit children from completed parent draws or saved warmup
transition endpoints. Children inherit frozen tuning, record their ancestry and use
independent random keys while the original chains keep advancing.

## 0.1.6

Added `lower_sample_batches` to inspect the compiler plans for stream startup and
the first round loop before running a chain.

## 0.1.5

`sample_batches` accepts an optional warmup callback for per-chain window closures,
divergences, freezes and failures at their exact rounds. Adaptive diagonal windows
report the stopping statistic and can include the moments used to compute it.

## 0.1.4

Added compact per-chain factors for fixed sampling and windowed warmup. Structured
warmup selects between supplied, diagonal, and learned Householder frames.

## 0.1.3

Added bounded streaming of completed draws with exact parallel-round timestamps.
Each chain can freeze its adaptive warmup and start contributing draws independently.
The stream reports jobs that exhaust their adaptation windows and continues with the others.

## 0.1.2

Warmup now supports independent choices of trajectory evidence, diagonal estimator,
initialization, memory, update frequency, and step-size acceptance statistic.
Fixed and adaptive window schedules can count gradients or transitions per chain.

## 0.1.1

Added optional gradient-batched warmup for a diagonal inverse mass and step size.
The result includes ready-to-sample jobs and per-chain costs for each evaluation window.
