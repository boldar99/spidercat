# 1 · From a row of numbers to a circuit

[Review index](README.md) · [Next — Marking](02-marking.md)

## Start with the row that looked scrambled

The reported row began with 0, 1 and then gaps even for tiny inputs.
For `t = 7` the first four sizes use fixed circuits. For `n = 3, 4, 5, 6`
the flag counts are 0, 1, 1, 2. A dash at 5 cannot be explained by a
hard cubic graph search. And a count of 1 at 17 is inconsistent with
the flag target.

Three separate things can happen here.

1. **A value appears under the wrong heading.** A stream of finished
   workers has no inherent column order. Printing bare strings in completion
   order can reproduce this symptom. The starting commit already specifies
   an ordered generator, so the pasted row alone cannot establish which
   version produced it. The current CLI explicitly requests ordered results.
   In a custom unordered loop, return `(n, t, value)` and place each value
   by key before printing. The PDFs locate cells by filename.
2. **An early cell delays the display.** Joblib buffers later completed
   results until the earlier one arrives. A worker can have saved `n = 50`
   while the row still stops at 25. Low CPU near the end is also expected
   when the last expensive search is running alone.
3. **A cell really is absent.** Some target graph orders fail the girth
   filter. Other searches can exhaust their budget. Reordering cannot fix
   either. See [the grid](coverage.csv) for the distinction.

Here is a small reference row from the saved preparations. Use it to
check column alignment without any simulation.

| n | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 24 | 25 | 26 | 27 | 28 | 50 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Flags at t = 7 | 0 | 1 | 1 | 2 | 3 | 4 | 4 | 6 | 6 | — | 8 | 16 | 16 | — | 18 | 18 | 31 | 61 |

## Work through n = 24, t = 7

Follow `process_cell`, `cat_state_FT` and `cat_state_FT_circular` in
[generate.py](../spidercat/generate.py). Here `n` counts output data
qubits and `p = 1` requests one spanning tree. The CLI variable `N`
sets the largest data size. Inside graph routines `N` often counts graph
vertices instead. We use `V` for the latter.

1. The effective threshold is `T = min(t, floor(n/2) − 1) = 7`.
   The [verification chapter](03-verification.md) explains the cap.
2. The density formula gives `25 / (25 + 10 + 10) = 5/9` marks per edge.
   To place 24 marks, round `24 / (5/9)` up to 44 edges, then to the next
   multiple of three, 45. Every cubic vertex has degree three and every
   edge has two ends, so `V = 2E/3 = 30`.
3. The tree uses `V − 1 = 29` edges. The remaining `45 − 29 = 16`
   supply flag checks. The number of CNOTs is `23 + 2 × 16 = 55`.
4. Open the [graph JSON](../spidercat/assets/circuits_data/cat_state_t7_n24_p1.json).
   `G.edges` lists all edges. `M_inv` groups them by mark multiplicity.
   The 21 zero-mark edges form nine paths, six of length three vertices
   and three of length four. `forest` is the **completed** spanning tree,
   which includes additional edges. `matching` records the assignments
   used during extraction.
5. In [spanning_tree.py](../spidercat/spanning_tree.py), union-find joins
   vertices along unmarked edges without forming cycles. Looking up both
   `(u, v)` and `(v, u)` matters because an undirected graph can enumerate
   an edge in either order after JSON loading. The merge heuristic joins
   components, then leaf matching and root selection feed
   [circuit_extraction.py](../spidercat/circuit_extraction.py).
6. Open the [Stim preparation](../spidercat/assets/circuits/cat_state_t7_n24_p1.stim).
   Data use indices 0–23 and flags 24–39. The first `M 30` and
   `DETECTOR rec[-1]` measure a flag and check its value. A single
   `CX` line may contain many control-target pairs.

## How the graph search spends time

A circular cubic graph starts with the numbered cycle and adds a perfect
matching of chords. LCF notation records the signed offsets of those chords.
The base commit `1675baf1` already shares known graphs between generators,
tries repeating offset patterns before unrestricted pairings, and can
repair a failed cut by swapping chords while protecting the girth.
See [_search_lcf and the circular generator](../spidercat/graphs_circular.py).
A candidate chord closing a path of length at most `T − 1` would create
a cycle of length at most `T`, so it is rejected.

The review branch adds three [known choices](../spidercat/graphs_known.py).
At order 30 the girth-seven choice admits 27 marks for `T = 6`.
The girth-eight choice stays available for `T = 7`. Order 34 fills
the next girth-eight cases. The 140-vertex graph uses a ten-offset
pattern repeated 14 times and supports `(100, 10)`. A known witness
can save many restarts. Its girth alone does not guarantee a marking.

For `T = 4, 6, 8` the first attempt builds unmarked paths while placing
chords. For `T < 9` the outer loop allows up to 100 circular attempts
with up to 1,000 candidate checks each, then a random-graph fallback.
At `T ≥ 9` those budgets drop to four by four and the random fallback
is skipped. Individual LCF searches have a separate step budget. None
of these is a wall-clock timeout.

## Why CPU use changed

The sweep works on one row at a time. It hands out one cell per task,
uses the default Joblib process backend, and caps workers at the reported
physical-core count or the number of columns, whichever is smaller.
Bundling 16 cells placed several long searches behind the same worker.
A long tail can remain even with single-cell scheduling.

For context, a local development probe regenerated the 48 cells from
3 to 50 at `t = 7` with per-cell seeds. The earlier 32-worker run took
106.47 s, including about 67 s in the `n = 26` cell. With the revised
search and scheduling, individual trials at 4, 8, 16 and 32 workers
took 0.90, 0.78, 0.84 and 1.28 s respectively. These were single
development runs with several changes at once. They cannot isolate the
effect of the worker count or predict the cost at `t = 11`.
The order-32 filter now rules out that `n = 26` search immediately.

## Cache and console semantics

| Display | What happened |
|---|---|
| `X` | All requested Stim files existed. With `--verify` the single-tree file is checked before returning. |
| Integer | The generated preparation met the flag target and was saved. Zero is a valid count. |
| `-` | The generator returned no circuit. Check the order filter and search limits. |
| `?` | The flag count disagreed with the target. The new Stim file was withheld. |
| Exception | The worker raised an error, for example a verification failure. The sweep can stop. |

The metadata file can be written before the final flag comparison. An
existing JSON file alone is insufficient evidence for a saved preparation.
For example, `(12, 5)` has metadata for a larger graph. The generator now
checks the target order before trying to reuse that graph. An existing
Stim file is still a cache hit unless the caller requests replacement.
