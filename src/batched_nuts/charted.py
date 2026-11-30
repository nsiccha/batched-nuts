"""PooledStreaming's online partial centering for a charted JAX module, such as one that
ReactiveKernelsPPL emits with `jax_source(built, plan; cells)`.

Such a module takes the partial centering of its cells as runtime data: every function
is `f(q, chart, **prepared)`, with `chart` a dict holding one value per cell, a float or
an array of the latent's shape. `endpoints(q, chart, **prepared)` returns each cell's
`{"location": l, "log_scale": s}` at the model point, `CELLS` lists the cells (`name`,
`target`, `level`), and `parameters(prepared)` (or `PARAMETERS`) gives each latent's
packed `start`, `stop` and `dims`, in column-major order. Its map is the one `Centering`
uses: a cell element in chart `c` is `c * l + z * exp(c * s)`.
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np

from batched_nuts.policy import Centering


class ChartedModule(NamedTuple):
    """A charted module's density, centering and maps, with the chart as one flat array.

    The chart array holds every cell's elements, in `CELLS` order and each cell's packed
    order: `chart[k]` is the centering of coordinate `centering.groups[k]`.
    """

    density: Callable  # density(q, chart): the module's log_density
    centering: Centering  # the cells' coordinates and their endpoints, for PooledStreaming
    target: Any  # (num_effects,) the centering each cell's model authors (0 noncentered)
    to_model: Callable  # to_model(q, chart): the packed model coordinates
    from_model: Callable  # from_model(u, chart): the chart coordinates of model coordinates
    dimension: int
    chart: Callable  # chart(array) -> the module's chart dict


def charted_module(module, prepared, *, z_low=3.29) -> ChartedModule:
    """Wrap `module` (charted, see the module docstring) with its `prepared` data.

    Use the density with `Jobs.chart` of shape `(num_jobs, len(centering.groups))` and
    `PooledStreaming(centering=...)`. A start chart of `target` runs the model's own
    coordinates. The prepared data are constants of the wrapped functions.

    Only cells whose location and log scale read no other cell (`level == 1`) are
    supported, since `Centering.prior` reads the coordinates outside the cells.
    """
    cells = list(module.CELLS)
    if not cells:
        raise ValueError("The module has no cells; emit it with jax_source(...; cells).")
    nested = [c["name"] for c in cells if int(c.get("level", 1)) != 1]
    if nested:
        raise ValueError(
            f"Cells {nested} read another cell; Centering supports level-1 cells only."
        )
    layout = (
        module.parameters(prepared) if hasattr(module, "parameters") else module.PARAMETERS
    )
    names, dims, blocks, target = [], [], [], []
    for cell in cells:
        name = cell["name"]
        entry = layout[name]
        start, stop = int(entry["start"]), int(entry["stop"])
        shape = tuple(int(d) for d in entry["dims"])
        if stop - start != int(np.prod(shape, dtype=int)):
            raise ValueError(
                f"Cell {name!r}: dims {shape} do not match its {stop - start} coordinates."
            )
        names.append(name)
        dims.append(shape)
        blocks.append(np.arange(start, stop))
        target.append(np.full(stop - start, float(cell.get("target", 0.0))))
    groups = np.concatenate(blocks)
    if np.unique(groups).size != groups.size:
        raise ValueError("Cells share coordinates.")
    target = np.concatenate(target)
    edges = np.cumsum([0] + [b.size for b in blocks])

    def chart(c):
        c = jnp.asarray(c)
        return {
            name: jnp.reshape(c[a:b], shape, order="F")
            for name, shape, a, b in zip(names, dims, edges[:-1], edges[1:], strict=True)
        }

    at_target = chart(target)

    def prior(q):
        ends = module.endpoints(q, at_target, **prepared)
        location, log_scale = (
            jnp.concatenate(
                [
                    jnp.ravel(jnp.broadcast_to(ends[name][key], shape), order="F")
                    for name, shape in zip(names, dims, strict=True)
                ]
            )
            for key in ("location", "log_scale")
        )
        return location, log_scale

    def density(q, c):
        return module.log_density(q, chart(c), **prepared)

    def to_model(q, c):
        return module.to_model(q, chart(c), **prepared)

    def from_model(u, c):
        return module.from_model(u, chart(c), **prepared)

    return ChartedModule(
        density=density,
        centering=Centering(groups, prior, z_low=z_low),
        target=target,
        to_model=to_model,
        from_model=from_model,
        dimension=int(module.dimension(prepared)),
        chart=chart,
    )
