"""Enumerate zero-detector edge sets by total atomic weight."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from functools import reduce
from itertools import combinations
from math import comb
from operator import xor

from spidercat.fault_analysis import GraphDEM, fold_mask


def boundary_mask(dem: GraphDEM, support: tuple[int, ...]) -> int:
    """XOR the raw effects first, then identify the two cat orientations."""
    mask = reduce(xor, (dem.unfolded_obs_masks[i] for i in support), 0)
    return fold_mask(mask, dem.num_qubits)


def detector_supports(
    dem: GraphDEM, limit: int, max_search_entries: int
) -> Iterator[tuple[int, ...]]:
    """Nonempty zero-syndrome subsets of edges with nonzero detector columns.

    Split a sorted k-tuple after floor(k/2) entries. Its halves must have
    equal syndromes. Requiring the left half to precede the right avoids
    generating a different partition of the same support a second time.
    """
    columns = dem.det_masks
    edges = [i for i, mask in enumerate(columns) if mask]
    limit = min(limit, len(edges))
    for left_size in range(1, limit // 2 + 1):
        size = comb(len(edges), left_size)
        if size > max_search_entries:
            raise MemoryError(
                f"Syndrome index needs {size} entries. Lower max_fault_weight "
                "or raise max_search_entries."
            )
        index = defaultdict(list)
        for left in combinations(edges, left_size):
            syndrome = reduce(xor, (columns[i] for i in left))
            index[syndrome].append(left)

        for right_size in (left_size, left_size + 1):
            if left_size + right_size > limit:
                break
            for right in combinations(edges, right_size):
                syndrome = reduce(xor, (columns[i] for i in right))
                for left in index.get(syndrome, ()):
                    if left[-1] < right[0]:
                        yield left + right


def accepted_supports(
    dem: GraphDEM, limit: int, max_search_entries: int
) -> Iterator[tuple[int, ...]]:
    """Include reducible patterns and every allowed choice of silent columns."""
    silent = [i for i, mask in enumerate(dem.det_masks) if not mask]
    for count in range(min(limit, len(silent)) + 1):
        yield from combinations(silent, count)
    for support in detector_supports(dem, limit, max_search_entries):
        for count in range(min(limit - len(support), len(silent)) + 1):
            for extra in combinations(silent, count):
                yield support + extra
