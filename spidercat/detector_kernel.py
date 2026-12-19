"""Zero-detector faults and their boundary distribution for one SpiderCat graph."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations

import networkx as nx
import numpy as np
import stim

from spidercat._elimination import DEFAULT_FACTOR_BYTES, InternalPlan, bins
from spidercat.fault_analysis import EdgeProbabilities, GraphDEM, fold_mask


def _check_limit(value: int | None, name: str) -> None:
    if value is not None and (not isinstance(value, int) or value < 0):
        raise ValueError(f"{name} must be a nonnegative integer.")


@dataclass(frozen=True)
class WeightDistribution:
    """Joint masses by folded weight, optionally ending in a pooled tail."""

    joint_probabilities: np.ndarray
    threshold: int | None

    @property
    def acceptance_probability(self) -> float:
        return float(self.joint_probabilities.sum())

    @property
    def conditional_probabilities(self) -> np.ndarray:
        if self.acceptance_probability == 0:
            raise ValueError("Cannot condition on zero acceptance probability.")
        return self.joint_probabilities / self.acceptance_probability

    def probability_above(self, t: int) -> float:
        """Return P(b > t | accepted), summing the small tail directly."""
        _check_limit(t, "t")
        if self.threshold is not None and t > self.threshold:
            raise ValueError("Cannot split the pooled tail above the stored threshold.")
        return float(self.conditional_probabilities[t + 1 :].sum())


@dataclass(frozen=True)
class BoundaryDistribution:
    """Joint mass P(all detectors clear, boundary mask = m) indexed by m.

    Bit i names mark_nodes[i]. Entry zero includes every accepted identity
    pattern. Complementary masks share a single representative.
    """

    mark_nodes: tuple[int, ...]
    joint_probabilities: np.ndarray

    @property
    def omitted_probability(self) -> float:
        return 0.0

    @property
    def acceptance_probability(self) -> float:
        return float(self.joint_probabilities.sum())

    @property
    def conditional_probabilities(self) -> np.ndarray:
        """Boundary distribution conditioned on all local detectors clearing."""
        acceptance = self.acceptance_probability
        if acceptance == 0:
            raise ValueError("Cannot condition on zero acceptance probability.")
        return self.joint_probabilities / acceptance

    def to_independent_stim_dem(self) -> stim.DetectorErrorModel:
        """Approximate the accepted distribution by independent error instructions.

        Each nonzero mask gets its conditional probability. Stim can then fire
        several masks together, whereas the exact table is categorical. Keep
        acceptance_probability separately when composing several spiders.
        """
        dem = stim.DetectorErrorModel()
        for mask, p in enumerate(self.conditional_probabilities):
            if mask and p:
                targets = [
                    stim.target_logical_observable_id(i)
                    for i in range(mask.bit_length())
                    if (mask >> i) & 1
                ]
                dem.append("error", float(p), targets)
        if dem.num_observables < len(self.mark_nodes):
            last = stim.target_logical_observable_id(len(self.mark_nodes) - 1)
            dem.append("logical_observable", [], [last])
        return dem


# Factor axes are sorted kernel-coordinate indices. A missing axis broadcasts.
_Factor = tuple[tuple[int, ...], np.ndarray]


def _multiply(factors: list[_Factor], max_factor_bits: int) -> _Factor:
    axes = tuple(sorted({i for scope, _ in factors for i in scope}))
    if len(axes) > max_factor_bits:
        raise ValueError(
            f"Need a factor with {len(axes)} bits (2**{len(axes)} float64 entries), "
            f"exceeding max_factor_bits={max_factor_bits}."
        )
    product = np.ones((2,) * len(axes))
    for scope, values in factors:
        product *= values.reshape(tuple(2 if i in scope else 1 for i in axes))
    return axes, product


@dataclass(frozen=True)
class DetectorKernel:
    """A basis of ker(D) in bit masks over dem.edges, reusable across noise models.

    The first n generators toggle individual boundary outputs. Each remaining
    generator toggles a vertex star including its boundary edge, if present,
    so it changes neither detectors nor unfolded boundary bits.
    """

    dem: GraphDEM
    basis_masks: tuple[int, ...]
    _edge_axes: tuple[tuple[int, ...], ...]
    _elimination_order: tuple[int, ...]
    _internal: InternalPlan

    @property
    def dimension(self) -> int:
        return len(self.basis_masks)

    def factor_bytes(self, threshold: int | None = None, *, fixed_mask: bool = False) -> int:
        """Largest single product for weights or one specified mask, excluding overhead."""
        _check_limit(threshold, "threshold")
        return self._internal.factor_bytes(threshold, fixed_mask)

    def weight_distribution(
        self,
        probabilities: EdgeProbabilities = 0.001,
        *,
        threshold: int | None = None,
        max_factor_bytes: int = DEFAULT_FACTOR_BYTES,
    ) -> WeightDistribution:
        """Sum all accepted fault orders by folded weight, with an optional exact tail."""
        _check_limit(threshold, "threshold")
        n = self.dem.num_qubits
        if threshold is not None and threshold > n // 2:
            raise ValueError("threshold must be at most floor(n/2).")
        rates = self.dem.edge_probabilities(probabilities)
        factors = self._internal.internal_factors(rates) + self._internal.boundary_factors(rates)
        mass = self._internal.contract(factors, max_factor_bytes, threshold)
        folded = np.zeros(n // 2 + 1 if threshold is None else threshold + 2)
        for ones, probability in zip(bins(n, threshold), mass, strict=True):
            weight = min(ones, n - ones)
            if threshold is not None and weight > threshold:
                weight = -1
            folded[weight] += probability  # -1 denotes the pooled tail.
        return WeightDistribution(folded, threshold)

    def failure_probability(
        self,
        probabilities: EdgeProbabilities = 0.001,
        *,
        threshold: int,
        max_factor_bytes: int = DEFAULT_FACTOR_BYTES,
    ) -> float:
        """Conditional Z-readout failure rate, including all atomic fault orders."""
        return self.weight_distribution(
            probabilities, threshold=threshold, max_factor_bytes=max_factor_bytes
        ).probability_above(threshold)

    def iter_faults(self) -> Iterator[tuple[int, int]]:
        """Yield (edge mask, unfolded boundary mask) once per accepted pattern.

        Includes the empty set. This visits 2**dimension patterns. Use
        evaluate() to sum probabilities without listing them individually.
        """
        boundary_bits = (1 << self.dem.num_qubits) - 1
        edges = 0
        yield 0, 0
        for step in range(1, 1 << self.dimension):
            # Consecutive Gray codes differ only at the lowest set bit of step.
            edges ^= self.basis_masks[(step & -step).bit_length() - 1]
            yield edges, (step ^ (step >> 1)) & boundary_bits

    def evaluate(
        self,
        probabilities: EdgeProbabilities = 0.001,
        *,
        max_factor_bits: int = 22,
    ) -> BoundaryDistribution:
        """Sum exact independent Bernoulli edge probabilities over the kernel.

        Probability inputs follow GraphDEM.to_stim_dem. Complementary masks
        are identified after combining the faults.

        The largest product and the final dense table each require at most
        2**max_factor_bits entries. Multiple factors may coexist in memory.
        """
        probs = self.dem.edge_probabilities(probabilities)
        if self.dem.num_qubits > max_factor_bits:
            raise ValueError(
                f"Boundary table needs {self.dem.num_qubits} bits, "
                f"exceeding max_factor_bits={max_factor_bits}."
            )

        # An edge fires iff its endpoints disagree. The root is pinned to 0.
        factors: list[_Factor] = []
        for axes, p in zip(self._edge_axes, probs):
            if len(axes) == 2:
                values = np.array([[1 - p, p], [p, 1 - p]])
            elif len(axes) == 1:
                values = np.array([1 - p, p])
            else:
                values = np.asarray(1 - p)  # A loop cannot cross a cut.
            factors.append((axes, values))

        # Sum out hidden vertices locally. Each sum replaces only the factors
        # touching that vertex, retaining correlations among its neighbours.
        for vertex in self._elimination_order:
            incident = [f for f in factors if vertex in f[0]]
            factors = [f for f in factors if vertex not in f[0]]
            axes, product = _multiply(incident, max_factor_bits)
            remaining = tuple(i for i in axes if i != vertex)
            factors.append((remaining, product.sum(axis=axes.index(vertex))))

        _, result = _multiply(factors, max_factor_bits)
        # Axis zero is the least significant boundary bit.
        joint = result.ravel(order="F")
        for low in range(len(joint) // 2):
            keep = fold_mask(low, self.dem.num_qubits)
            drop = keep ^ (len(joint) - 1)
            joint[keep] += joint[drop]
            joint[drop] = 0
        return BoundaryDistribution(self.dem.mark_nodes, joint)


def _elimination_order(graph: nx.Graph, hidden: set[int]) -> tuple[int, ...]:
    """Greedy minimum degree with fill edges. Consumes a private graph copy."""
    graph.add_nodes_from(hidden)
    order = []
    while hidden:
        vertex = min(hidden, key=lambda i: (graph.degree[i], i))
        graph.add_edges_from(combinations(list(graph[vertex]), 2))
        graph.remove_node(vertex)
        hidden.remove(vertex)
        order.append(vertex)
    return tuple(order)


def compute_detector_kernel(dem: GraphDEM) -> DetectorKernel:
    """Build the full detector kernel of a connected SpiderCat graph.

    The internal zero-syndrome patterns are cuts, since D spans the cycle
    space. Fix the root's side to zero to count each cut once. On a tree path
    from the root to mark m, cut parity telescopes to the side x_m of m.
    For a desired output bit b_m, the boundary fault must then be x_m XOR b_m.
    Thus the free coordinates are the n outputs and the |V|-1 non-root sides.
    """
    n = dem.num_qubits
    vertices = sorted(v for v in dem.G_exp if v != dem.root)
    side = {v: n + i for i, v in enumerate(vertices)}
    output = {v: i for i, v in enumerate(dem.mark_nodes)}
    basis = [0] * (n + len(vertices))
    detectors = [0] * len(basis)
    marks = [0] * len(basis)
    scopes = []
    graph = nx.Graph()
    for edge_idx, (u, v) in enumerate(dem.edges):
        if u == v:
            scopes.append(())
            continue
        axes = [] if u == dem.root else [side[u]]
        if v == "boundary":
            axes.append(output[u])
        elif v != dem.root:
            axes.append(side[v])
        for axis in axes:
            basis[axis] |= 1 << edge_idx
            detectors[axis] ^= dem.det_masks[edge_idx]
            marks[axis] ^= dem.unfolded_obs_masks[edge_idx]
        scopes.append(tuple(sorted(axes)))
        if len(axes) == 2:
            graph.add_edge(*axes)

    # Check the coordinate change against the actual DEM columns before use.
    expected_marks = [1 << i for i in range(n)] + [0] * len(vertices)
    if any(detectors) or marks != expected_marks or len(basis) != dem.num_edges - dem.num_detectors:
        raise ValueError(
            "Expected the cycle detectors and rooted boundary masks of build_graph_dem()."
        )

    # Counting or pinning the outputs removes the boundary axes up front.
    internal_graph = graph.subgraph(side.values()).copy()
    internal_order = _elimination_order(internal_graph, set(side.values()))
    internal = InternalPlan(n, tuple(scopes), internal_order)
    dense_order = _elimination_order(graph, set(side.values()))
    return DetectorKernel(dem, tuple(basis), tuple(scopes), dense_order, internal)
