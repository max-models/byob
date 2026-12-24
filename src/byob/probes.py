"""Probe measurements and their interpolation onto a grid.

A `Probe` fixes one quantity (``"density"``, ``"electron_temperature"``,
``"ion_temperature"``, ...) at one position. `fill_probes` spreads the
probes of a quantity over the nodes of a uniform grid by solving a
(bi)harmonic equation on the grid graph with the probe nodes held fixed. Walls
and the domain boundary are zero-gradient, so values flow around electrodes
instead of through them. Positive quantities are interpolated in log space.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.csgraph
import scipy.sparse.linalg
import scope_profiler as sp
from methodcard import ConvergenceProblem, method

from byob._profiling import PROFILE_TAGS

__all__ = ["Probe", "UniformGrid", "fill_probes"]


@dataclass(frozen=True)
class Probe:
    """One measured or prescribed ``value`` of ``quantity`` at ``position`` (m)."""

    quantity: str
    position: tuple[float, ...]
    value: float


@dataclass(frozen=True)
@method(
    equations={
        "nodes": r"x_{d,k} = x_{d,\mathrm{lo}} + k\, h_d, \qquad h_d = \frac{x_{d,\mathrm{hi}} - x_{d,\mathrm{lo}}}{N_d - 1}, \qquad k = 0, \dots, N_d - 1",
        "nearest_node": r"k_d(\mathbf x) = \min\left(\max\left(\operatorname{rint}\frac{x_d - x_{d,\mathrm{lo}}}{h_d},\, 0\right),\, N_d - 1\right)",
    },
    assumptions=(
        r"a tensor grid; the first and last node of each axis lie on the bounds",
    ),
)
class UniformGrid:
    """Nodes of a uniform tensor grid; the first and last node lie on the bounds.

    `from_grid` takes the bounds and node counts of a
    `mpiarray.grid.Grid` (or anything with those three attributes).
    """

    lower_bound: tuple[float, ...]
    upper_bound: tuple[float, ...]
    num_gridpoints: tuple[int, ...]

    @classmethod
    def from_grid(cls, grid) -> UniformGrid:
        """Return the uniform grid with the bounds and node counts of ``grid``."""
        return cls(
            tuple(float(v) for v in grid.lower_bound),
            tuple(float(v) for v in grid.upper_bound),
            tuple(int(v) for v in grid.num_gridpoints),
        )

    @property
    def ndim(self) -> int:
        """Return the number of dimensions."""
        return len(self.num_gridpoints)

    @property
    def axes(self) -> tuple[np.ndarray, ...]:
        """Return the node coordinates along each axis."""
        return tuple(
            np.linspace(lo, hi, n)
            for lo, hi, n in zip(
                self.lower_bound, self.upper_bound, self.num_gridpoints, strict=True
            )
        )

    @property
    def spacing(self) -> np.ndarray:
        """Return the node spacing along each axis."""
        upper, lower = np.array(self.upper_bound), np.array(self.lower_bound)
        return (upper - lower) / (np.array(self.num_gridpoints) - 1)

    def points(self) -> np.ndarray:
        """Return all node positions, component-major ``(ndim, n)`` in C order."""
        mesh = np.meshgrid(*self.axes, indexing="ij")
        return np.stack([m.ravel() for m in mesh])

    def nearest_node(self, position: Sequence[float]) -> tuple[int, ...]:
        """Return the index of the node nearest to ``position``.

        A position outside the grid gets the nearest edge node.
        """
        index = np.rint(
            (np.asarray(position) - np.array(self.lower_bound)) / self.spacing
        ).astype(int)
        return tuple(np.clip(index, 0, np.array(self.num_gridpoints) - 1).tolist())


def _probe_node(grid: UniformGrid, probe: Probe) -> tuple[int, ...]:
    """Return the node nearest to ``probe``, which must lie within the grid bounds."""
    position = np.asarray(probe.position, dtype=float)
    if position.shape != (grid.ndim,):
        raise ValueError(
            f"{probe.quantity!r} probe at {probe.position} needs {grid.ndim} "
            f"components, one per dimension of the grid"
        )
    lower, upper = np.array(grid.lower_bound), np.array(grid.upper_bound)
    # a millionth of a cell: a position on a bound may be outside by rounding
    slack = 1e-6 * (upper - lower) / np.maximum(np.array(grid.num_gridpoints) - 1, 1)
    if not np.all((position >= lower - slack) & (position <= upper + slack)):
        raise ValueError(
            f"{probe.quantity!r} probe at {probe.position} lies outside the grid, "
            f"from {grid.lower_bound} to {grid.upper_bound} (in m)"
        )
    return grid.nearest_node(probe.position)


def _graph_links(
    active: np.ndarray, spacing: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the links of the grid graph: both flat node indices and the weight.

    Neighbouring active nodes are linked; a link along an axis weighs
    ``1/spacing**2``. Links to inactive nodes and across the domain boundary are
    dropped, a zero-gradient condition there.
    """
    shape = active.shape
    index = np.arange(active.size).reshape(shape)
    rows, cols, weights = [], [], []
    for axis in range(active.ndim):
        lo = [slice(None)] * active.ndim
        hi = [slice(None)] * active.ndim
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        both = active[tuple(lo)] & active[tuple(hi)]
        rows.append(index[tuple(lo)][both])
        cols.append(index[tuple(hi)][both])
        weights.append(np.full(int(both.sum()), spacing[axis] ** -2))
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(weights)


def _graph_laplacian(active: np.ndarray, spacing: np.ndarray) -> sparse.csr_array:
    """Return the Laplacian of the grid graph of `_graph_links`."""
    i, j, w = _graph_links(active, spacing)
    adjacency = sparse.coo_array(
        (np.concatenate([w, w]), (np.concatenate([i, j]), np.concatenate([j, i]))),
        shape=(active.size, active.size),
    ).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    return sparse.csr_array(sparse.diags_array(degree) - adjacency)


class _ProbeFill:
    """The fills of several quantities on one grid, sharing their factorizations.

    The matrix of the free nodes depends only on which nodes hold a probe, so
    quantities probed at the same nodes share one factorization when they are
    filled one after the other.
    """

    def __init__(
        self,
        grid: UniformGrid,
        solid: np.ndarray | None,
        method: Literal["biharmonic", "harmonic"],
    ) -> None:
        self.grid = grid
        shape = grid.num_gridpoints
        self.active = (
            np.ones(shape, dtype=bool) if solid is None else ~np.asarray(solid)
        )
        self.method = method
        self._factorized: np.ndarray | None = None  # the free nodes of the last solve
        self._factorization: scipy.sparse.linalg.SuperLU | None = None

    @cached_property
    def _laplacian(self) -> sparse.csr_array:
        return _graph_laplacian(self.active, self.grid.spacing)

    @cached_property
    def _links(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _graph_links(self.active, self.grid.spacing)

    @cached_property
    def _operator(self) -> sparse.csr_array:
        laplacian = self._laplacian
        return laplacian if self.method == "harmonic" else laplacian.T @ laplacian

    @cached_property
    def _regions(self) -> np.ndarray:
        """The label of the connected region of every node."""
        return scipy.sparse.csgraph.connected_components(
            self._laplacian != 0, directed=False
        )[1]

    def _round_off_error(self) -> ValueError:
        message = (
            f"round-off spoils the {self.method} interpolation: the grid spacings "
            f"{self.grid.spacing} m differ too much or the grid is too fine"
        )
        if self.method == "biharmonic":
            message += "; method='harmonic' stands far more"
        return ValueError(message)

    def _apply_laplacian(self, values: np.ndarray) -> np.ndarray:
        """Return ``L u`` from the differences across the links.

        On flat cells the products of the matrix with ``u`` cancel to many digits;
        the differences do not.
        """
        i, j, w = self._links
        flow = w * (values[i] - values[j])
        size = values.size
        return np.bincount(i, flow, size) - np.bincount(j, flow, size)

    def _solve(
        self, solver: scipy.sparse.linalg.SuperLU, values: np.ndarray, free: np.ndarray
    ) -> np.ndarray:
        """Return the free values for the given fixed ones, zero at the free nodes.

        Starts from zero and corrects with the residual until the correction is
        small, which removes the round-off of the ill-conditioned matrix.
        """
        values = values.copy()
        scale = np.max(np.abs(values))
        for step in range(10):
            residual = self._apply_laplacian(values)
            if self.method == "biharmonic":
                residual = self._apply_laplacian(residual)
            correction = solver.solve(residual[free])
            values[free] -= correction
            if step > 0 and not np.max(np.abs(correction)) > 1e-8 * scale:
                return values[free]  # also at NaN, from a NaN probe
        raise self._round_off_error()

    def _factorize(self, free: np.ndarray) -> scipy.sparse.linalg.SuperLU:
        """Return the factorization of the symmetric positive definite free block.

        Only the last one is kept: in 3D each takes hundreds of MB. It is tried on
        equal probe values, whose fill is that value everywhere: on a matrix that is
        singular in double precision the solution misses it.
        """
        if (
            self._factorization is None
            or self._factorized is None
            or not np.array_equal(free, self._factorized)
        ):
            self._factorized = self._factorization = None
            try:
                solver = scipy.sparse.linalg.splu(
                    self._operator[free][:, free].tocsc(),
                    permc_spec="MMD_AT_PLUS_A",
                    diag_pivot_thresh=0.0,
                    options={"SymmetricMode": True},
                )
            except RuntimeError as error:  # "Factor is exactly singular"
                raise self._round_off_error() from error
            uniform = self._solve(solver, np.where(free, 0.0, 1.0), free)
            if not np.max(np.abs(uniform - 1.0)) < 1e-6:
                raise self._round_off_error()
            self._factorized, self._factorization = free, solver
        return self._factorization

    @sp.profile("byob.fill_probes", tags=PROFILE_TAGS)
    def fill(self, probes: Sequence[Probe], *, log: bool = True) -> np.ndarray:
        """Return the values of ``probes`` spread over the grid, see `fill_probes`."""
        if not probes:
            raise ValueError("need at least one probe")
        shape, active = self.grid.num_gridpoints, self.active.ravel()
        values = np.array([p.value for p in probes], dtype=float)
        if log:
            if np.any(values <= 0):
                raise ValueError("log interpolation needs positive probe values")
            values = np.log(values)

        fixed = np.zeros(active.size, dtype=bool)
        target = np.zeros(active.size)
        for probe, value in zip(probes, values, strict=True):
            flat = np.ravel_multi_index(_probe_node(self.grid, probe), shape)
            if not active[flat]:
                raise ValueError(f"probe at {probe.position} lies inside a wall")
            fixed[flat], target[flat] = True, value

        # A region without a probe stays NaN, one with a single probe node is uniform.
        regions = self._regions
        region_value = np.full(regions.max() + 1, np.nan)
        region_value[regions[fixed]] = target[fixed]
        result = region_value[regions]
        result[fixed] = target[fixed]
        probe_nodes = np.bincount(regions[fixed], minlength=region_value.size)
        free = (probe_nodes[regions] > 1) & ~fixed
        if free.any():
            solver = self._factorize(free)
            result[free] = self._solve(solver, np.where(fixed, target, 0.0), free)
        result = result.reshape(shape)
        return np.exp(result) if log else result


def _fill_probes_problem() -> ConvergenceProblem:
    """The biharmonic fill of four probes in 1D against its limit, a cubic spline.

    In 1D, minimising the squared graph Laplacian with the probe nodes fixed tends
    to the cubic spline through the probes with zero slope at the domain ends
    (the zero-gradient condition of the dropped links).
    """
    from scipy.interpolate import CubicSpline

    positions, values = (0.0, 0.25, 0.5, 1.0), (1.0, 3.0, 2.0, 0.5)
    spline = CubicSpline(positions, values, bc_type="clamped")
    probes = [Probe("q", (x,), v) for x, v in zip(positions, values, strict=True)]

    def error(spacing: float) -> float:
        grid = UniformGrid((0.0,), (1.0,), (round(1.0 / spacing) + 1,))
        filled = fill_probes(grid, probes, log=False)
        return float(np.max(np.abs(filled - spline(grid.axes[0]))))

    return ConvergenceProblem(error, steps=[1 / 64, 1 / 128, 1 / 256, 1 / 512])


@method(
    equations={
        "log": r"u_k = \ln Q_k, \qquad Q_k = e^{u_k}",
        "harmonic": r"(L u)_k = 0",
        "biharmonic": r"(L^{\mathsf T} L\, u)_k = 0 \quad\Longleftrightarrow\quad \min_{u_U} \lVert L u \rVert^2",
        "laplacian": r"L_{kl} = -\frac{1}{h_d^2} \text{ for active neighbours } k, l \text{ along axis } d, \qquad L_{kk} = -\sum_{l \ne k} L_{kl}",
        "system": r"M_{UU}\, u_U = -M_{UF}\, u_F, \qquad M = L \text{ or } L^{\mathsf T} L",
    },
    order=1,
    assumptions=(
        r"$F$ the probe nodes (each probe snapped to its nearest node; the later of two on one node wins; one outside the grid or on a wall node is refused), $U$ the free nodes: active and connected to a probe",
        r"links to wall nodes and across the domain boundary dropped: zero gradient there, a mirror node with the same value",
        r"harmonic: a weighted mean of the neighbours, no overshoot (discrete maximum principle), a logarithmic cusp at a point probe in 2D and 3D",
        r"biharmonic (default): a discrete thin-plate spline, smooth through the probes, small overshoots possible between them",
        r"`log` (default) interpolates $\ln Q$, so positive quantities stay positive; wall nodes and regions without a probe are NaN",
        r"$M_{UU}$ is symmetric positive definite and is factorized directly (`scipy.sparse.linalg.splu`, symmetric mode, minimum-degree ordering) and refined with the residual, formed from the differences across the links, until the correction is below $10^{-8}$; `Background.build` factorizes once for all quantities with the same probe nodes",
        r"a connected region with one probe node takes the value of the probe, without a solve",
        r"the condition number grows with the fourth power of the ratio of the spacings and of the nodes per axis (biharmonic; the square for harmonic); where the refinement does not converge, or equal probe values do not give a uniform fill, a `ValueError` is raised. Up to 401 x 401 nodes, spacings that differ by a factor of 100 (biharmonic) or $10^5$ (harmonic) are solved",
        r"the order is that of the biharmonic fill in 1D, against the cubic spline through the probes with zero slope at the domain ends",
    ),
    problem=_fill_probes_problem,
)
def fill_probes(
    grid: UniformGrid,
    probes: Sequence[Probe],
    *,
    solid: np.ndarray | None = None,
    log: bool = True,
    method: Literal["biharmonic", "harmonic"] = "biharmonic",
) -> np.ndarray:
    """Interpolate ``probes`` over the nodes of ``grid``.

    ``"biharmonic"`` minimises the squared Laplacian, a discrete thin-plate
    spline: smooth through the probes, but it may overshoot them a little
    between probes. ``"harmonic"`` solves Laplace's equation: it never
    overshoots, but in 2D and 3D it has a logarithmic cusp at every probe.

    ``solid`` (boolean, grid-shaped) marks nodes inside walls; they are left out
    of the solve and set to NaN. With ``log`` the logarithm of the values is
    interpolated, which keeps positive quantities positive. A single probe gives
    a uniform field. Every connected region of non-solid nodes needs a probe,
    otherwise it is set to NaN. A probe inside a wall or outside the bounds of
    ``grid`` raises a `ValueError`, and so does a fill that round-off spoils: a
    ``"biharmonic"`` one on cells some hundred times longer than wide or on lines
    of tens of thousands of nodes, a ``"harmonic"`` one far beyond that.
    """
    return _ProbeFill(grid, solid, method).fill(probes, log=log)
