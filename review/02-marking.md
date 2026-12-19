# 2 · Why these markings work

[Review index](README.md) · [Previous — Generation](01-generation.md) · [Next — Verification](03-verification.md)

Read [GraphMarker](../spidercat/markings.py) alongside
[the marking tests](../tests/test_markings.py). In this chapter `V`
denotes the number of graph vertices, `E = 3V/2` the number of edges,
`n` the requested marks and `T` the effective threshold.

## The inequality behind the solver

Consider a connected tree of `s` vertices inside a cubic graph. Its
`s − 1` internal edges consume two degree slots each. Its boundary has

```text
3s − 2(s − 1) = s + 2 edges.
```

Counting internal edges once and adding the boundary gives `2s + 1`
distinct edges touching the tree. Even if every boundary mark is
assigned to the tree side, at most `s + 2` marks may touch it. For
binary markings that is equivalent to **at least s − 1 unmarked edges**
touching the tree. A cut of size at most `T` only needs trees up to
`s = T − 2`. This argument depends on a separate check excluding small
cuts with cycles on both sides.

A related fix in `find_marking_property_violation` concerns marks sitting
on a cut. If the two sides contain 2 and 3 internal marks and there are
3 on the boundary, the worst split is 4 against 4. Assigning everything
to either extreme misses it. The largest achievable smaller side is

```text
min(internal_A + cut_marks, internal_B + cut_marks, floor(total / 2)).
```

The exhaustive routine tries vertex subsets, so the large single-tree
checker avoids using it.

## Exact counts and local SAT constraints

The old interface accepted `max_marks` and optimized a weighted objective
before trimming marks. The code now asks for `GraphMarker(G, num_marks=n)`
and calls `find_solution(T)`. Success returns an edge-to-multiplicity
dictionary. Always check for `None` before accessing its values.

| T | How the solver proceeds |
|---|---|
| 2 | Start with two marks per edge and reduce to the requested total. |
| 3 | Start with one per edge and remove from path-cover edges first. |
| 4 | Forbid a marked edge surrounded entirely by marked neighbours. |
| 5–7 | Add branch constraints around every possible centre. |
| 8 | Try the forest construction first. The general fallback adds explicit bounds for all six-vertex trees to the T = 7 constraints. |
| 9, 11 | Split the numbered Hamiltonian cycle into balanced paths and check the forest. |
| 10 | Try contiguous blocks on the cycle, then arbitrary small trees, under a SAT conflict budget. |

For `T = 4…8` the general SAT formulation uses one Boolean per edge.
A totalizer encodes equality to `n` over **edge variables only**.
Auxiliary variables are allocated above existing IDs. When a path cover
is supplied, each end must claim a marked edge outside the cover and two
ends cannot claim the same edge. A candidate can guide SAT without
constraining the final answer. For example, at `T = 7` the solver first
tries unmarked paths with at least three vertices. If the assumptions
fail it solves again without them.

Why allow a vertex whose three incident edges are all marked? Its
one-vertex cut has size three and meets the bound exactly. A blanket
requirement that every vertex touch an unmarked edge discards valid
solutions. The test `test_valid_markings_can_have_an_isolated_vertex`
forces this pattern and independently counts touched marks.

### Reading the branch clauses

Take a centre and three directions. For each direction the score is the
number of marks touched by the branch, including its attachment edge,
minus the number of branch vertices. A zero-length branch counts just
the attachment edge. The three scores must sum to at most three, since
the centre contributes the remaining vertex to `s`.

`_add_cnf_branches` shares threshold variables for one- and two-vertex
branches. The size-four cut already rules out a score of three on a
two-vertex branch. To exceed three, the smallest possible patterns of
maximum scores are permutations of `(2, 2, 0)` and `(2, 1, 1)`.
The clauses forbid both. For `T = 7` the layouts `(2, 1, 1)` and
`(2, 2, 0)` also describe the maximum *branch lengths* needed to cover
a tree on five vertices. Each direction can be shortened independently.

## How an unmarked forest certifies a marking

A spanning forest of `k` components contains `V − k` edges.
Mark every edge outside it. The requested count fixes `k` exactly.

```text
n = E − (V − k) = V/2 + k
k = n − V/2
```

Suppose a connected set touches `r` vertices of one forest component.
If it contains only part of that component, each connected piece of
the intersection has an outgoing forest edge. Its internal and outgoing
edges together contribute at least one edge per included vertex. A
whole component contributes `r − 1` instead. The only way to fall
below `s − 1` unmarked edges is to include at least **two whole
components**. The construction rules that out.

### Odd thresholds and the t = 9 example

[At n = 100 and t = 9](../spidercat/assets/circuits_data/cat_state_t9_n100_p1.json)
there are 134 vertices and 201 edges. We need `100 − 67 = 33` paths.
`_cycle_paths` starts them at `floor(i × 134 / 33)` for `0 ≤ i < 33`.
It keeps the consecutive edges inside each path unmarked. This gives
31 paths of four vertices and two of five. They use 101 unmarked edges,
leaving the required 100 marks. Two whole paths need at least eight
vertices, while the largest relevant tree has only seven. The circuit
has 68 flags and 235 CNOTs.

At `T = 11` the same argument uses five-vertex paths and trees of at
most nine vertices. For [n = 88](../spidercat/assets/circuits_data/cat_state_t11_n88_p1.json),
126 vertices split into 24 paths of five and one of six. This gives
64 flags and 215 CNOTs.

### Even thresholds and the t = 10 traceback

At `T = 10` the previous dispatcher reached `raise NotImplementedError`
when a graph finally made it to the marking stage. Joblib forwarded the
worker exception. Earlier skipped sizes had never exercised that branch.

A relevant tree may have eight vertices. Two four-vertex components
would fit exactly, so distinct four-vertex components must have **no
edge between them**. Then their union cannot be connected without a
ninth vertex. [For n = 100](../spidercat/assets/circuits_data/cat_state_t10_n100_p1.json)
the 140-vertex witness needs 30 components. Solving
`4a + 5(30 − a) = 140` gives ten short and twenty long trees.

`_tree_cover` chooses exactly one covering tree per vertex and enforces
separation of the short trees. It tries contiguous intervals first and
then more general trees. Each solver call has a 15,000-conflict budget.
`_forest_marking` checks the returned forest, edge count, component sizes
and separation. `None` at this stage can mean a failed construction or
budget exhaustion. It cannot establish that all possible markings fail.

For `T = 4, 6, 8` [circular_graph_with_unmarked_paths](../spidercat/graphs_circular.py)
can design the ring together with the marking. Splitting a long path
into two segments and reconnecting them with a chord creates more
positions between short paths. The remaining chords must avoid both
short cycles and adjacency between short components.

The high-threshold code currently supports exact counts with no supplied
path cover. `T > 11` has no general dispatcher here. A row labelled
`t = 11` can still use a smaller method when `n` is small.
