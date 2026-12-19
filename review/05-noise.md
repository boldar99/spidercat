# 5 · What leaves a spider?

**Start here for stochastic optimisation.** This chapter follows one 12-leg cat from the saved circuit to an error rate. [Chapter 6](06-elimination.md) explains the exact calculations. [Chapter 7](07-approximations.md) compares the cutoffs, independent events and optimisation scores. The three chapters stand on their own.

The examples below use [noise_example.py](noise_example.py), the [12-leg preparation](../spidercat/assets/circuits/cat_state_t2_n12_p1.stim) and physical gate error parameter `p = 0.001`. You can follow the numbers on the page without running Python. With the dependencies installed, run the following from the project root.

```bash
python -m review.noise_example
python -m unittest discover -s tests
```

## Two questions about the same preparation

The cat has twelve data qubits and three detector bits. We accept a shot if all three detectors are clear. Among accepted shots we want to know how often **more than two** data qubits are wrong. The readout is in the Z basis. A cat and its global bit flip are equivalent, so eleven flipped bits count as one.

Writing A for acceptance and b for folded output weight, this example gives

| Quantity | Probability |
|---|---:|
| A | 0.9818304184532363 |
| Any nonidentity error given acceptance, b > 0 | 0.0032139304 |
| Failure given acceptance, b > 2 | 0.00000009249100373 |

These are three different numbers. The first tells us how frequently we have to retry. The second includes correctable errors. The third is the standalone cat failure rate for this threshold. A decoded SpiderCSS logical failure depends on where those errors propagate.

## Choose an API by the question

| Question | Call | Output |
|---|---|---|
| How often does the circuit actually fail in a sample? | `simulate_circuit(info, shots=N)` | Shot counts, accepted histogram and estimates |
| How often does this graph model fail in a sample? | `simulate_dem(dem, rates, shots=N, threshold=t)` | Same statistics |
| What is the exact probability of passing? | `kernel.acceptance_probability(rates)` | Scalar |
| What is the exact conditional failure rate? | `kernel.failure_probability(rates, threshold=t)` | Scalar |
| Which weights contribute? | `kernel.weight_distribution(rates)` | Every folded weight |
| How much mass lies above t? | `kernel.weight_distribution(rates, threshold=t)` | Bins 0 through t plus one tail |
| Which legs are affected? | `kernel.evaluate(rates)` | Dense exact mask table |
| What happens at specific locations? | `kernel.evaluate(rates, masks=[3, 5])` | Exact selected classes |
| Which classes have weight at most L? | `kernel.evaluate(rates, max_boundary_weight=L)` | Exact selected classes and omitted mass |
| What do faults through order K contribute? | `kernel.evaluate(rates, max_fault_weight=K)` | Partial class masses and omitted mass |
| Can I draw accepted errors with locations? | `kernel.sample_accepted(rates, shots=N)` | Boolean array with N rows and n columns |
| Can I inspect each accepted support? | `kernel.iter_faults()` | Stream of raw mask pairs, including the empty set |
| Which accepted supports contain no smaller accepted support? | `kernel.irreducible_faults()` | Reusable groups of minimal supports |
| Can I score many edge weight assignments? | `table.evaluate_polynomial_matrix(weights)` | Multiplicities by output and fault weight |

## From physical p to graph rates

```python
from spidercat import match_circuit, simulate_circuit, simulate_dem
from spidercat.simulate import SimulationInfo

n, t, p = 12, 2, 0.001
info = SimulationInfo.init("spider-cat", n, t, p, 1, "Z")
matched = match_circuit(info)
kernel, rates = matched.kernel, matched.rates
dem = kernel.dem
```

[SimulationInfo](../spidercat/simulate.py) loads an archived preparation and applies the existing noise convention. The one- and two-qubit gate parameters are p. Initialisation and measurement use 2p/3, with zero idle noise. The new sampling wrapper always uses the requested fresh shot count, even if archived results would reduce `info.num_samples`.

[match_circuit](../spidercat/circuit_dem.py) builds a graph directly from this circuit. Each CNOT gives a vertex. Along a live data or flag wire, connect consecutive vertices. The second use of a flag as a target closes a cycle and identifies its detector. A flag may control other gates in between. Each final data wire gets a mark. If two wires leave the same final gate, an extra leaf distinguishes their outputs.

Stim sees a detector mask and eleven relative output bits. Bit i records the XOR of wire i with the last data wire. Flipping all twelve wires leaves those eleven bits unchanged. The matcher permutes the graph masks into circuit order and looks up each Stim error by this full signature. For independent probabilities p and q with the same signature the combined probability is

```text
P(exactly one fires) = p (1 − q) + (1 − p) q
```

When several edges have the same signature the matcher puts the combined rate on the first one. This preserves the joint detector and folded-output law. It does **not** reconstruct unique physical fault locations. In particular, truncating by graph fault count after this grouping is a modelling choice. The matcher raises for unsupported circuits or unmatched signatures. The small-case `matched.reference_distribution()` independently propagates every detector and relative-output state through the Stim DEM and maps the accepted block back to mark order.

## Reading an output mask

Here `matched.wires` is `(1, 2, 0, 3, 4, 5, 8, 6, 7, 9, 10, 11)`. Mask 3 means marks 0 and 1, hence **physical wires 1 and 2**. Its complement 4092 names the same class. Ties at six flipped bits go to the smaller integer.

```python
one = kernel.evaluate(rates, masks=[3, 4092])
print(one.conditional_probabilities)  # {3: about 7.211758e-8}

tail = kernel.weight_distribution(rates, threshold=2)
print(tail.acceptance_probability)   # about 0.98183041845
print(tail.probability_above(2))     # about 9.249100373e-8
```

All returned distributions fold complements. A dense table puts zero at the unused index. A sparse table has one key per retained class. Use the raw iterator for diagnostics that need to distinguish the two orientations. See the [result types](../spidercat/distributions.py).

## A sampling check that can resolve the signal

At this p, a hundred thousand circuit shots should yield about 0.009 failures above weight two. Zero observed failures would be ordinary. For a more informative smoke test, compare the frequency of **any** nonidentity error.

```python
settings = dict(shots=100_000, threshold=0, seed=23)
circuit = simulate_circuit(info, **settings)
graph = simulate_dem(dem, rates, **settings)
```

| One run | Attempts | Accepted | b > 0 | Conditional estimate |
|---|---:|---:|---:|---:|
| Stim circuit | 100,000 | 98,215 | 299 | 0.003044 |
| Graph DEM | 100,000 | 98,111 | 312 | 0.003180 |
| Direct accepted sampling | 100,000 conditional draws | 100,000 | 307 | 0.003070 |

The exact answer is about 0.003214. The three samples need only agree within sampling uncertainty. The third row has no rejection stage, so its accepted count cannot estimate the device's acceptance rate. For Monte Carlo results `failure_probability` is undefined (`None`) when all shots were rejected. Keep `shots`, `accepted` and `failures` alongside each estimate. The [Monte Carlo wrappers](../spidercat/monte_carlo.py) use 250,000 shots per batch by default.

## If you already have a graph

```python
from spidercat import build_graph_dem, compute_detector_kernel
from spidercat.circuit_extraction import expand_graph_and_forest
from spidercat.spanning_tree import inject_root_nodes
from spidercat.utils import load_solution_triplet

graph, forest = expand_graph_and_forest(*load_solution_triplet(12, 2, 1))
roots = inject_root_nodes(graph, forest)
dem = build_graph_dem(graph, forest, root=roots)
kernel = compute_detector_kernel(dem)
print(kernel.failure_probability(0.001, threshold=2))  # about 3.59808e-7
```

This last p is a **uniform edge probability**. The saved construction and the archived circuit may also have different layouts. Keep the rates with the graph that generated them. Probability inputs can be a scalar, a vector in `dem.edges` order or a dictionary keyed by edges. The existing split-weight dictionary convention adds the parts of one edge. For independent events with identical flips, use the odd-parity rule above.

Next, [follow one elimination step and the sampling pass](06-elimination.md).
