"""Zero-detector faults and their boundary distribution for one SpiderCat graph."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import combinations

import networkx as nx
import numpy as np

from spidercat._elimination import DEFAULT_FACTOR_BYTES, Conditional, InternalPlan, bins
from spidercat._supports import accepted_supports, boundary_mask
from spidercat.distributions import (
    BoundaryDistribution,
    SparseBoundaryDistribution,
    WeightDistribution,
    _check_limit,
)
from spidercat.fault_analysis import EdgeProbabilities, GraphDEM, fold_mask
from spidercat.irreducible import IrreducibleFaults, irreducible_supports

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

    def irreducible_faults(
        self,
        *,
        max_fault_weight: int | None = None,
        max_boundary_weight: int | None = None,
        max_excess_fault_weight: int | None = None,
        max_search_entries: int = 2_000_000,
        max_supports: int = 1_000_000,
    ) -> IrreducibleFaults:
        """Group minimal nonempty accepted supports by folded boundary mask.

        Apply the three optional filters to each support before merging.
        A zero excess limit retains only k <= b. Safety limits raise rather
        than returning a silently truncated model.
        """
        _check_limit(max_fault_weight, "max_fault_weight")
        _check_limit(max_boundary_weight, "max_boundary_weight")
        if max_excess_fault_weight is not None and not isinstance(max_excess_fault_weight, int):
            raise ValueError("max_excess_fault_weight must be an integer.")
        limit = self.dem.num_detectors + 1
        if max_fault_weight is not None:
            limit = min(limit, max_fault_weight)
        groups = {}
        count = 0
        for support in irreducible_supports(self.dem, limit, max_search_entries):
            mask = boundary_mask(self.dem, support)
            b = mask.bit_count()
            if max_boundary_weight is not None and b > max_boundary_weight:
                continue
            if max_excess_fault_weight is not None and len(support) - b > max_excess_fault_weight:
                continue
            count += 1
            if count > max_supports:
                raise MemoryError("Irreducible support cache exceeds max_supports.")
            groups.setdefault(mask, []).append(support)
        return IrreducibleFaults(self.dem, groups)

    def acceptance_probability(
        self,
        probabilities: EdgeProbabilities = 0.001,
        *,
        max_factor_bytes: int = DEFAULT_FACTOR_BYTES,
    ) -> float:
        """Boundary faults cannot trigger detectors, so sum just the internal factors."""
        rates = self.dem.edge_probabilities(probabilities)
        factors = self._internal.internal_factors(rates)
        return float(self._internal.contract(factors, max_factor_bytes)[0])

    def sample_accepted(
        self,
        probabilities: EdgeProbabilities = 0.001,
        *,
        shots: int,
        batch_size: int = 250_000,
        seed: int | None = None,
        max_factor_bytes: int = DEFAULT_FACTOR_BYTES,
    ) -> np.ndarray:
        """Draw folded output rows of shape (shots, n) conditional on acceptance.

        Each row is one categorical sample. The batch size limits scratch
        space, while the returned array stores all requested rows.
        """
        _check_limit(shots, "shots")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        rates = self.dem.edge_probabilities(probabilities)
        factors = self._internal.internal_factors(rates)
        steps: list[Conditional] = []
        acceptance = self._internal.contract(factors, max_factor_bytes, conditionals=steps)
        if acceptance[0] == 0:
            raise ValueError("Cannot condition on zero acceptance probability.")

        rng = np.random.default_rng(seed)
        n = self.dem.num_qubits
        samples = np.empty((shots, n), dtype=bool)
        for start in range(0, shots, batch_size):
            batch = samples[start : start + batch_size]
            sides = {}
            for step in reversed(steps):
                # Each neighbour was eliminated later and has already been drawn.
                index = tuple(sides[v] for v in step.neighbours)
                p = step.probability[index]
                sides[step.vertex] = (rng.random(len(batch)) < p).astype(np.int8)

            for bit, edge in enumerate(self.dem.boundary_edge_indices):
                axes = self._edge_axes[edge]
                side = sides[axes[1]] if len(axes) == 2 else 0
                batch[:, bit] = side ^ (rng.random(len(batch)) < rates[edge])

            if n:
                weight = batch.sum(axis=1)
                # On ties the smaller integer has its most significant bit clear.
                flip = (2 * weight > n) | ((2 * weight == n) & batch[:, -1])
                batch ^= flip[:, None]
        return samples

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
        masks: Iterable[int] | None = None,
        max_boundary_weight: int | None = None,
        max_fault_weight: int | None = None,
        max_factor_bytes: int = DEFAULT_FACTOR_BYTES,
        max_classes: int = 1_000_000,
        max_search_entries: int = 2_000_000,
    ) -> BoundaryDistribution | SparseBoundaryDistribution:
        """Sum exact independent Bernoulli edge probabilities over the kernel.

        Probability inputs follow GraphDEM.to_stim_dem. Complementary masks
        are identified after combining the faults.

        With no selection, return the dense table, limited by max_factor_bits.
        Specify masks or max_boundary_weight for exact selected output classes.
        max_fault_weight limits atomic supports, including reducible ones. Any
        selection returns a sparse table normalised by the full acceptance.
        max_factor_bytes guards internal products in the sparse methods.
        """
        probs = self.dem.edge_probabilities(probabilities)
        _check_limit(max_boundary_weight, "max_boundary_weight")
        _check_limit(max_fault_weight, "max_fault_weight")
        if masks is not None and max_boundary_weight is not None:
            raise ValueError("Choose either masks or max_boundary_weight.")
        if masks is not None or max_boundary_weight is not None or max_fault_weight is not None:
            return self._sparse(
                probs,
                masks,
                max_boundary_weight,
                max_fault_weight,
                max_factor_bytes,
                max_classes,
                max_search_entries,
            )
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

    def _sparse(
        self, rates, masks, boundary_limit, fault_limit, max_bytes, max_classes, max_search_entries
    ):
        n = self.dem.num_qubits
        internal = self._internal.internal_factors(rates)
        acceptance = float(self._internal.contract(internal, max_bytes)[0])
        selected = None
        if masks is not None:
            selected = set()
            for mask in masks:
                selected.add(fold_mask(mask, n))
                if len(selected) > max_classes:
                    raise MemoryError("Mask selection exceeds max_classes.")

        if fault_limit is not None:
            joint, excluded = self._by_fault_order(
                rates, fault_limit, boundary_limit, selected, max_classes, max_search_entries
            )
            omitted = excluded + self._internal.fault_tail(rates, fault_limit, max_bytes)
        else:
            if selected is None:
                boundary_limit = min(boundary_limit, n // 2)
                selected = _classes_through(n, boundary_limit, max_classes)
            joint = {}
            for mask in selected:
                # Pin the two orientations separately to avoid carrying output axes.
                value = 0.0
                for orientation in {mask, mask ^ ((1 << n) - 1)}:
                    boundary = self._internal.boundary_factors(rates, orientation)
                    value += float(self._internal.contract(internal + boundary, max_bytes)[0])
                joint[mask] = value
            if boundary_limit is None:
                omitted = max(0.0, acceptance - math.fsum(joint.values()))
            else:
                weights = self.weight_distribution(
                    rates, threshold=boundary_limit, max_factor_bytes=max_bytes
                )
                omitted = float(weights.joint_probabilities[-1])
        return SparseBoundaryDistribution(self.dem.mark_nodes, joint, acceptance, omitted)

    def _by_fault_order(
        self, rates, limit, boundary_limit, selected, max_classes, max_search_entries
    ):
        """Accumulate complete Bernoulli-pattern probabilities through the cutoff."""
        # Factor out the no-fault product in log space. Handle deterministic
        # edges separately so neither log(0) nor division by zero is needed.
        required = {i for i, p in enumerate(rates) if p == 1}
        base = math.fsum(math.log1p(-p) for p in rates if p < 1)
        log_odds = [math.log(p) - math.log1p(-p) if 0 < p < 1 else 0.0 for p in rates]
        joint = dict.fromkeys(selected or (), 0.0)
        excluded = 0.0
        for support in accepted_supports(self.dem, limit, max_search_entries):
            if not required.issubset(support) or any(rates[i] == 0 for i in support):
                continue
            p = math.exp(base + math.fsum(log_odds[i] for i in support))
            mask = boundary_mask(self.dem, support)
            if (selected is not None and mask not in selected) or (
                boundary_limit is not None and mask.bit_count() > boundary_limit
            ):
                excluded += p
                continue
            joint[mask] = joint.get(mask, 0.0) + p
            if len(joint) > max_classes:
                raise MemoryError("Atomic expansion exceeds max_classes.")
        return joint, excluded


def _classes_through(n: int, limit: int, max_classes: int) -> Iterator[int]:
    count = sum(math.comb(n, b) for b in range(limit + 1))
    if 2 * limit == n and n:
        count -= math.comb(n, limit) // 2
    if count > max_classes:
        raise MemoryError(
            f"Requested {count} boundary classes, exceeding max_classes={max_classes}."
        )
    for b in range(limit + 1):
        for positions in combinations(range(n), b):
            mask = sum(1 << bit for bit in positions)
            if fold_mask(mask, n) == mask:
                yield mask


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
