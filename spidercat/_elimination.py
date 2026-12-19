"""Eliminate internal vertex bits, keeping either output axes or counts.

A factor has one leading count axis followed by sorted binary vertex axes.
The count axis has length one for ordinary (scalar-valued) factors.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

DEFAULT_FACTOR_BYTES = 64 << 20


@lru_cache(maxsize=512)
def bins(legs: int, threshold: int | None) -> tuple[int, ...]:
    """Possible counts of ones among the legs already processed.

    Ones and zeroes can only accumulate. Once both exceed the threshold,
    the final folded weight must exceed it too. Use -1 for this absorbing bin.
    """
    if threshold is None or legs <= 2 * threshold + 1:
        return tuple(range(legs + 1))
    return (*range(threshold + 1), -1, *range(legs - threshold, legs + 1))


@dataclass(frozen=True)
class Factor:
    axes: tuple[int, ...]
    values: np.ndarray
    legs: int = 0

    def aligned(self, axes: tuple[int, ...]) -> np.ndarray:
        """Insert singleton dimensions at absent axes for NumPy broadcasting."""
        return self.values.reshape(
            (len(self.values),) + tuple(2 if v in self.axes else 1 for v in axes)
        )


def _convolve(left, right, left_legs, right_legs, threshold):
    """Multiply polynomials in the count variable, pointwise in the vertex bits."""
    if left_legs == 0 or right_legs == 0:
        return left * right

    indices = {b: i for i, b in enumerate(bins(left_legs + right_legs, threshold))}
    shape = np.broadcast_shapes(left.shape[1:], right.shape[1:])
    product = np.zeros((len(indices), *shape))
    for i, a in enumerate(bins(left_legs, threshold)):
        for j, b in enumerate(bins(right_legs, threshold)):
            total = a + b if a >= 0 and b >= 0 else -1
            if total not in indices:
                total = -1
            product[indices[total]] += left[i] * right[j]
    return product


def _multiply(factors: list[Factor], threshold: int | None, max_bytes: int) -> Factor:
    axes = tuple(sorted({v for f in factors for v in f.axes}))
    legs = sum(f.legs for f in factors)
    size = 8 * (1 << len(axes)) * len(bins(legs, threshold))
    if size > max_bytes:
        raise MemoryError(f"Factor needs {size} bytes, exceeding max_factor_bytes={max_bytes}.")

    if legs == 0:
        # Dense tables and fixed-mask queries have no count variable.
        values = np.ones((1,) + (2,) * len(axes))
        for factor in factors:
            values *= factor.aligned(axes)
        return Factor(axes, values)

    # Multiply the scalars first so they don't repeatedly scale a large histogram.
    values = np.ones((1,) * (len(axes) + 1))
    processed = 0
    for f in sorted(factors, key=lambda f: f.legs):
        values = _convolve(values, f.aligned(axes), processed, f.legs, threshold)
        processed += f.legs
    return Factor(axes, values, legs)


@dataclass(frozen=True)
class Conditional:
    """P(vertex = 1 | remaining neighbours) for one reverse-sampling step."""

    vertex: int
    neighbours: tuple[int, ...]
    probability: np.ndarray


@dataclass(frozen=True)
class EliminationPlan:
    """Kernel coordinates 0..n-1 are output bits. The rest label free vertices."""

    n: int
    edge_axes: tuple[tuple[int, ...], ...]
    order: tuple[int, ...]

    def factor_bytes(
        self, threshold: int | None = None, fixed_mask: bool = False, *, keep_outputs: bool = False
    ) -> int:
        """Dry run with scopes and leg counts only. Several factors can coexist."""
        scopes = []
        for axes in self.edge_axes:
            boundary = bool(not keep_outputs and axes and axes[0] < self.n)
            scopes.append((set(axes[1:] if boundary else axes), int(boundary and not fixed_mask)))

        largest = 8
        for v in (*self.order, None):
            incident = [s for s in scopes if v is None or v in s[0]]
            scopes = [s for s in scopes if v is not None and v not in s[0]]
            axes = set().union(*(scope for scope, _ in incident))
            legs = sum(count for _, count in incident)
            largest = max(largest, 8 * (1 << len(axes)) * len(bins(legs, threshold)))
            if v is not None:
                scopes.append((axes - {v}, legs))
        return largest

    def edge_factors(self, rates: list[float], *, keep_outputs: bool = False) -> list[Factor]:
        """Bernoulli factors for internal edges and optionally explicit output bits."""
        factors = []
        for axes, p in zip(self.edge_axes, rates, strict=True):
            if not keep_outputs and axes and axes[0] < self.n:
                continue
            if len(axes) == 2:
                values = np.array([[1 - p, p], [p, 1 - p]])
            elif axes:
                values = np.array([1 - p, p])
            else:
                values = np.asarray(1 - p)  # A self-loop cannot cross the cut.
            factors.append(Factor(axes, values[None, ...]))
        return factors

    def boundary_factors(self, rates: list[float], mask: int | None = None) -> list[Factor]:
        """Boundary fault = XOR of vertex side and requested output.

        With no mask, row y is the coefficient of z**y. With a mask, select
        just the desired row and leave no count variable.
        """
        factors = []
        for axes, p in zip(self.edge_axes, rates, strict=True):
            if not axes or axes[0] >= self.n:
                continue
            values = np.array([[1 - p, p], [p, 1 - p]])
            if len(axes) == 1:
                values = values[:, 0]  # Mark at the pinned root.
            if mask is None:
                factors.append(Factor(axes[1:], values, legs=1))
            else:
                bit = (mask >> axes[0]) & 1
                factors.append(Factor(axes[1:], values[bit : bit + 1]))
        return factors

    def fault_tail(self, rates: list[float], k: int, max_bytes: int) -> float:
        """Joint mass of accepted supports larger than k, without subtracting from one."""
        if k >= len(rates):
            return 0.0
        factors = []
        for axes, p in zip(self.edge_axes, rates, strict=True):
            # Count fired edges instead of marked legs. Boundary faults are
            # independent of vertex assignments when outputs are summed out.
            if axes and axes[0] < self.n:
                factors.append(Factor((), np.array([1 - p, p]), legs=1))
            elif len(axes) == 2:
                equal = np.eye(2)
                factors.append(Factor(axes, np.stack(((1 - p) * equal, p * (1 - equal))), legs=1))
            elif axes:
                factors.append(Factor(axes, np.diag([1 - p, p]), legs=1))
            else:
                factors.append(Factor((), np.array([1 - p, 0]), legs=1))
        mass = self.contract(factors, max_bytes, k)
        return float(mass[k + 1 :].sum())

    def contract(
        self,
        factors: list[Factor],
        max_bytes: int,
        threshold: int | None = None,
        *,
        conditionals: list[Conditional] | None = None,
    ) -> np.ndarray:
        """Sum over internal sides. Any explicit output axes follow the count axis."""
        for v in self.order:
            incident = [f for f in factors if v in f.axes]
            factors = [f for f in factors if v not in f.axes]
            product = _multiply(incident, threshold, max_bytes)
            remaining = tuple(u for u in product.axes if u != v)
            values = product.values.sum(axis=1 + product.axes.index(v))
            if conditionals is not None:
                # Only internal Bernoulli factors are present during sampling.
                # Zero-mass neighbours can never be sampled in the reverse pass.
                one = product.values[0].take(1, axis=product.axes.index(v))
                probability = np.divide(one, values[0], out=np.zeros_like(one), where=values[0] > 0)
                conditionals.append(Conditional(v, remaining, probability))
            factors.append(Factor(remaining, values, product.legs))
            # Release this product before allocating the next, potentially wider one.
            del product, incident
        return _multiply(factors, threshold, max_bytes).values
