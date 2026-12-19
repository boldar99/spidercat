"""Minimal zero-syndrome supports and a reusable independent-event approximation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations, product
from math import prod

import stim

from spidercat._supports import detector_supports
from spidercat.distributions import independent_dem
from spidercat.fault_analysis import EdgeProbabilities, GraphDEM

Support = tuple[int, ...]


def _minimal(columns: tuple[int, ...], support: Support) -> bool:
    """Given XOR zero, minimality means all but the last column are independent.

    If a proper subset sums to zero, either it or its complement avoids
    the final column. Use the highest set bit as a binary elimination pivot.
    """
    pivots = {}
    for index in support[:-1]:
        value = columns[index]
        while value:
            bit = value.bit_length() - 1
            if bit not in pivots:
                pivots[bit] = value
                break
            value ^= pivots[bit]
        else:
            return False
    return True


def irreducible_supports(dem: GraphDEM, limit: int, max_search_entries: int) -> Iterator[Support]:
    """Expand identical detector columns only after testing minimality."""
    if limit < 1:
        return
    groups = defaultdict(list)
    for i, column in enumerate(dem.det_masks):
        if column == 0:
            yield (i,)  # Includes every boundary edge and any internal bridge.
        else:
            groups[column].append(i)
    if limit < 2:
        return
    for group in groups.values():
        yield from combinations(group, 2)
    if limit < 3:
        return

    # A larger minimal support cannot contain either a silent edge or a
    # duplicate column pair. At most d+1 columns can be minimally dependent.
    columns = tuple(groups)
    for support in detector_supports(columns, limit, max_search_entries):
        if _minimal(columns, support):
            for edges in product(*(groups[columns[i]] for i in support)):
                yield tuple(sorted(edges))


@dataclass(frozen=True)
class IndependentBoundaryModel:
    """Independent event rates. Their sum need not be one."""

    mark_nodes: tuple[int, ...]
    event_probabilities: dict[int, float]

    def to_independent_stim_dem(self) -> stim.DetectorErrorModel:
        return independent_dem(len(self.mark_nodes), self.event_probabilities.items())


@dataclass(frozen=True)
class IrreducibleFaults:
    """Reusable supports grouped by folded mask, including silent supports at zero."""

    dem: GraphDEM
    supports: dict[int, list[Support]]

    @property
    def num_supports(self) -> int:
        return sum(map(len, self.supports.values()))

    @property
    def num_classes(self) -> int:
        """Number of distinct nonidentity boundary effects."""
        return len(self.supports) - int(0 in self.supports)

    def evaluate(self, probabilities: EdgeProbabilities = 0.001) -> IndependentBoundaryModel:
        """Assign each support the product of its edge rates, then merge by odd parity.

        This leading-order model ignores correlations between shared edges.
        It does not enumerate exact accepted patterns or estimate acceptance.
        """
        rates = self.dem.edge_probabilities(probabilities)
        events = {}
        for mask, supports in self.supports.items():
            if not mask:
                continue
            odd = 0.0
            for support in supports:
                p = prod(rates[i] for i in support)
                odd = odd * (1 - p) + (1 - odd) * p
            events[mask] = odd
        return IndependentBoundaryModel(self.dem.mark_nodes, events)
