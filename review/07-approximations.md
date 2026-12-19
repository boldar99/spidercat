# 7 · What gets discarded, and when?

The [exact methods](06-elimination.md) use the full Bernoulli pattern probability. The two cutoffs below apply to different objects. Start from [the same twelve-leg circuit](05-noise.md), with `kernel`, `rates` and `dem` defined there.

## Two cutoffs with the same number

```python
selected = kernel.evaluate(rates, max_boundary_weight=2)
partial = kernel.evaluate(rates, max_fault_weight=2)
```

| Query | What is kept | Omitted conditional probability |
|---|---|---:|
| Boundary limit 2 | Every contribution to classes with b ≤ 2 | 9.24910037 × 10⁻⁸ |
| Atomic limit 2 | Every accepted support with k ≤ 2 | 1.75726612 × 10⁻⁷ |

A three-fault pattern can leave a single output error. The first query keeps that contribution and the second discards it. A pattern that cancels to identity is still relevant to acceptance. In both cases the denominator is the full acceptance. Check that the sum of `conditional_probabilities.values()` plus `omitted_probability` is one, up to rounding.

**Boundary selection** evaluates each mask and its complement separately. Limit L below half the cat size gives 1 + n + choose(n,2) + … + choose(n,L) classes. At exactly half the size retain half the tie masks. The output dictionary can still grow large. For n = 50 and L = 4, there are 251,176 classes and up to 502,352 contractions. Use the histogram if locations are unnecessary. For a boundary cutoff the omitted probability is calculated directly with the threshold method, so budget for that product too. For an explicit list such as `masks=[3, 5]`, the omitted mass uses subtraction and may lose precision near zero.

**Atomic selection** enumerates nonzero detector columns by splitting a sorted k-tuple after floor(k/2) entries. Both halves must have the same detector XOR for the whole tuple to be accepted. An index keyed by this XOR finds candidate pairs. Requiring every left index to precede every right index selects just one partition. Silent columns can be added in arbitrary combinations within the budget. This also includes reducible supports. See [the enumeration code](../spidercat/_supports.py).

For each retained support we include probabilities of absent faults. We precompute the no-fault log probability and add log odds on fired edges. Deterministic edges are handled separately. To measure the missing mass directly, `fault_tail` runs a second count calculation with one power per fired edge, including boundary edges. With both limits active, add the excluded low-order patterns to that tail. The [sparse tests](../tests/test_sparse_kernel.py) compare these quantities with explicit enumeration.

For a partially known failure rate, sum the retained conditional masses with b > t. This is a lower bound. Adding the full omitted conditional mass is an upper bound. A pure boundary cutoff at L = t is special. Its entire omitted mass is exactly the failure probability.

## Minimal supports are a different approximation

A **support** is a set of edge indices. It is irreducible if it is nonempty, has zero detector XOR and has no smaller nonempty accepted subset. With cycle-basis detectors an internal irreducible support is a bond, a cut with both sides connected. A silent edge is irreducible on its own. This includes every boundary edge and internal bridges.

```python
all_minimal = kernel.irreducible_faults()
filtered = kernel.irreducible_faults(
    max_fault_weight=6,
    max_boundary_weight=4,
    max_excess_fault_weight=0,
)
events = filtered.evaluate(rates)
print(filtered.num_supports, filtered.num_classes)
print(events.event_probabilities)
stim_model = events.to_independent_stim_dem()
```

The plan can be reused with new rates on the same graph. `supports[mask]` lists tuples of edge indices. Key zero, when present, records silent supports for inspection. `num_classes` excludes identity. Each optional filter is checked **before merging**, so a costly support cannot borrow eligibility from a cheap one with the same mask.

| Parameter | Test on each support |
|---|---|
| `max_fault_weight=K` | k ≤ K |
| `max_boundary_weight=L` | b ≤ L |
| `max_excess_fault_weight=0` | k ≤ b |
| `max_excess_fault_weight=1` | k ≤ b + 1 |
| `max_excess_fault_weight=None` | No excess restriction |

A weight-three effect can also be made by three boundary faults. Under comparable small edge probabilities a four-fault internal route to that effect is of higher order. The zero-excess filter discards it. Strongly unequal edge rates can invalidate this intuition.

### How to verify minimality

Consider a support whose detector columns XOR to zero. Remove its last column. If any nonempty subset of the remaining columns XORs to zero, the original was reducible. Conversely, if a proper zero subset contains the last column, its nonempty complement avoids that column and also has zero XOR. Thus all but the last column must be linearly independent. This gives the bound k ≤ d + 1 for d detectors.

[irreducible.py](../spidercat/irreducible.py) uses binary elimination to test independence. Equal nonzero columns form irreducible pairs. A larger irreducible support cannot contain such a pair, so the search uses one representative per distinct column, then expands all choices of physical graph edges. The [tests](../tests/test_irreducible.py) independently check the proper-subset definition.

On the **saved graph** at n = 50, t = 5, a cutoff K = 6 gives 10,642 supports and 4,068 nonidentity classes. The zero-excess filter leaves 823 nonidentity classes. Packed mask-and-rate records would need about 12.9 KiB for those 823 entries. This Python implementation also stores dictionaries, support tuples and a temporary syndrome index. The packed estimate is only a lower bound on storage.

The default limits are one million retained supports for an irreducible plan, one million classes for a sparse probability table, and two million left-half index entries for either search. The guards raise `MemoryError` without returning an incomplete result. Adjust `max_supports`, `max_classes` or `max_search_entries` only after estimating memory. These are counts, not byte budgets. Unrestricted searches can become infeasible even when the eventual merged table is small.

### How to interpret a rate

For each minimal support the approximation uses the product of its fired edge rates. It omits absent-edge factors. Mechanisms with the same folded effect are combined by odd parity. A support with edge rates 0.1 and 0.2 contributes 0.02. Another assumed-independent mechanism for the same output at 0.03 gives a merged rate of 0.0488. The independence assumption can fail when supports share edges. The result is an event model whose rates need not sum to one. Use `kernel.acceptance_probability(rates)` separately.

Even the exact table's `to_independent_stim_dem()` changes the distribution. In the categorical table a shot picks one mask. In an independent DEM two nonzero masks can fire together and XOR to a third effect. For a sparse table the export also leaves out the omitted mass. Use `sample_accepted` for exact local correlations.

## The polynomial score

```python
import numpy as np
from spidercat import compute_boundary_fault_table

table = compute_boundary_fault_table(dem.G_exp, dem.F_exp, L=3, root=dem.root)
weights = np.ones(dem.num_edges, dtype=int)
matrix = table.evaluate_polynomial_matrix(weights)
print(matrix)
```

```text
                     k = 1    2    3
               b = 1    12    0    0
                   2     0   73    0
                   3     0    0  322
```

The first cell counts twelve boundary singles. Each cell sums the products of the listed edge multiplicities over selected supports. Row sums recover `evaluate_polynomial(weights, mode="boundary_weight")`. Column sums recover `mode="fault_weight"`. A leading batch axis scores many weight assignments. Use `include_boundary_faults=False` on the matrix for internal cuts only.

The [fault table](../spidercat/fault_analysis.py) enforces k ≤ b ≤ L and additional matching and component conditions. It pairs eligible cuts with disjoint boundary faults via elementary symmetric polynomials. These are filtered multiplicities. They lack the full probability factors and acceptance normalisation. The [matrix test](../tests/test_fault_polynomials.py) compares each cell against explicit fault sets. For optimisation I would use this cheap score to screen candidates, then reevaluate promising layouts with the exact threshold calculation at the desired physical p.

## Taking the model into SpiderCSS

Keep the output wire map and the local acceptance alongside any pushed-out model. The strongest local option is to sample one correlated output row per accepted cat. A histogram loses wire labels. An independent export trades correlations for convenience. A further choice would be to split a connecting CNOT into two independent half-CNOTs. That approximation loses cross-spider correlations even if each local calculation is exact. The code in this branch stops at the SpiderCat interface. It does not change SpiderCSS synthesis, decoder or CNOT noise.

Before composing, check that the two complementary representatives really are equivalent at the downstream interface. Compare a small full circuit against the composed model using the same physical rates and decoder. Record flags, downstream discards and failures separately.

[Return to the API table](05-noise.md) or [read the probability checks](noise_example.py).
