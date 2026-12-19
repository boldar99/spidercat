
# SpiderCat: Optimal Fault-Tolerant Cat State Preparation

This repository contain the source code to generate $\textsf{CAT}$ states using the method described in https://arxiv.org/abs/2603.05391.

<img src="figures/spidercat.jpeg" align="left" width="300px" />

**Abstract of the Paper**

The ability to fault-tolerantly prepare $\textsf{CAT}$ states, also known as multi-qubit GHZ states, is an important primitive for quantum error correction. It is required for Shor-style syndrome extraction, and can also be used as a subroutine for doing fault-tolerant state preparation of CSS codewords. Existing approaches to fault-tolerant $\textsf{CAT}$ state preparations have been found using computationally expensive heuristics involving SAT solving, reinforcement learning, or exhaustive analysis.

In this paper, we constructively find optimal circuits for $\textsf{CAT}$ states in a more scalable way. In particular, we derive formal lower bounds on the number of CNOT gates required for circuits implementing $n$-qubit $\textsf{CAT}$ states that do not spread errors of weight at most $t$ for $1\leq t \leq 5$. We do this by using fault-equivalent rewrites of ZX-diagrams to reduce it to a problem of characterising certain 3-regular simple graphs. We then provide families of such optimal graphs for infinitely many values of $n$ and $t\leq5$.

By encoding the construction of optimal graphs as a constraint satisfaction problem we find explicit constructions for circuits that match this lower bound on CNOT count for all $n\leq50$ and $t \leq 5$ and for nearly all pairs $(n,t)$ with $n\leq 100$ and $t\leq 5$ or $n\leq 50$ and $t\leq 7$, significantly extending the regimes that were achievable by previous methods and improving the resource counts for existing constructions. We additionally show how to trade CNOT count against depth, allowing us to construct constant-depth fault-tolerant implementations using $O(n)$ ancilla and $O(n)$ CNOT gates.

[Offline review of generation, markings, verification and resource counts](review/README.md)

[Stochastic noise guide and API comparison](review/05-noise.md) ·
[Worked example](review/noise_example.py) · [Memory estimates for archived circuits](review/noise-memory.csv)

## Repository Structure

The core code for generating $\textsf{CAT}$ states is located in the `spidercat` folder. This folder contains the implementation of the methods, as well as scripts used to obtain new circuits, simulations, and visualizations.

### Core Methods:
 - `benchmark.py`: Benchmarks different spanning forests.
 - `circuit_extraction.py`: Contains the code necessary to extract a circuit from a graph, a spanning forest, roots for the trees in the forest, markings on the graph, and perfect matchings from leaves to markings. Note that the paper primarily describes methods using a spanning tree, in which case the spanning forest has a single component.
 - `draw.py`: Functions to visualize the data structures used for $\textsf{CAT}$ state extraction.
 - `detector_kernel.py`: [Compute the boundary distribution after local flag postselection](#detector-kernel).
 - `fault_analysis.py`: Build a graph detector error model (DEM) or a filtered fault table for weight optimization.
 - `graphs_amsterdam.py`: An experimental method for generating high-$t$ $\textsf{CAT}$ states by construction.
 - `graphs_circular.py`: Methods for generating solutions based on Hamiltonian graphs.
 - `graphs_random.py`: Implements the hill-climbing algorithm described in the paper to generate graphs with no non-local cuts.
 - `markings.py`: Methods to find valid markings for a given $t$ on a graph.
 - `mdsf.py`: Algorithms for minimum degree/diameter spanning forests and approximate k-centers.
 - `nonlocal_cut.py`: A SAT-solver-based approach to quickly check for the presence of a non-local $t$-cut.
 - `path_cover.py`: An experimental method to extract circuits using path covers or Hamiltonian paths via SAT solvers.
 - `spanning_tree.py`: Functions for finding spanning trees and forests as described in the paper.
 - `syndrome_measurement.py`: Methods to build and extract syndrome measurement circuits for fault-tolerant error correction.
 - `utils.py`: General utility functions.

### Scripts:
 - `generate.py`: (Re)generates $\textsf{CAT}$ states of various sizes $n$, distances $t$, and spanning forest components $p$. Generated circuits are saved to the `circuits` folder; the intermediate data structures are stored in `circuits_data`.
 - `simulate.py`: Automatically generates simulation data using Stim, utilizing the circuits in the `circuits` folder. Results are saved in `simulation_data`.
 - `visualise.py`: Plots resource counts from saved circuits and statistics from simulations.

### Notebooks:
Some demos and experimental ideas can be found in the `notebooks` folder:
 - `cat_state_density_lower_bound.ipynb`: Simple implementation of the lower bounds on the number of CNOTs and flags required to implement a $\textsf{CAT}$ state.
 - `circ_to_dag.ipynb`: Converts circuits to DAG representations for analysis.
 - `circuit_extract_demo.ipynb`: A demonstration of the circuit extraction process.
 - `decoding.ipynb`: A proof-of-concept implementation and test of decoding using Tesseract.
 - `demo.ipynb`: General demonstration of the repository's capabilities.
 - `estimate_logical_error_rate.ipynb`: Estimates logical error rates for extracted circuits.
 - `random.ipynb`: Experiments with random graph constructions.
 - `shor_syndrome_measurement.ipynb`: Explores Shor-style syndrome measurement.
 - `syndrome_measurement.ipynb`: Demonstrates syndrome measurement techniques.

## Flag and CNOT heatmaps

From the repository root, run

```sh
python -m spidercat.visualise --circuit-heatmaps --max-n 100 --max-t 11
```

This reads `spidercat/assets/circuits/cat_state_t{t}_n{n}_p1.stim` for
`n = 3…100` and `t = 1…11` by default. It writes `plots/flag_heatmap.pdf`
and `plots/cnot_heatmap.pdf` without running simulations or reading benchmarks.
Flags count qubits beyond the `n` data qubits. Each CX target pair counts
as one CNOT. Gray cells indicate missing files. In a notebook, use
`spidercat.visualise.load_circuit_metrics()` to get the same counts as a DataFrame.

## Checking single-tree preparations

Run `python -m spidercat.generate --verify` to check the configured sweep,
including cached `p=1` circuits. To check just one saved circuit, run

```sh
python -m spidercat.verify spidercat/assets/circuits/cat_state_t10_n100_p1.stim --n 100 --t 10
```

For each fault weight $w \le t$, a preparation must signal a detector or
leave at most $w$ flipped data bits, identifying complementary masks via
the cat stabilizer $X^{\otimes n}$. This is the [SpiderCat no-spread
condition](https://arxiv.org/abs/2603.05391). A single output flip is
allowed at weight one. A distance search that treats every output flip as
a logical failure would measure a different quantity.

The checker accepts ideal single-root circuits with data qubits first and
individual postselection detectors. It reads the Stim gates independently
of the saved JSON. It checks the ideal stabilizers, then reconstructs the
marked graph, excludes nonlocal cuts with PySAT and checks the incident
marks on all relevant local trees. Small cases use exhaustive Stim fault
signatures. A structural rejection means the proof does not apply. It need
not be an explicit fault that spreads.

For effective $T=9$ or $11$, the generator splits the numbered cycle into
unmarked paths of at least four or five vertices respectively. For $T=10$
it searches for unmarked trees of four and five vertices, with no edges
between distinct four-vertex trees. These are sufficient constructions.
A dash in the table means no target circuit was generated for that cell.
In particular, exhausting a search budget does not prove nonexistence.

## Detector kernel

For a standalone cat failure rate, compute the weight tail directly. The
[offline walkthrough](review/05-noise.md) covers circuit matching, Monte Carlo,
exact and truncated distributions, conditional sampling, irreducible models
and the polynomial score. Run `python -m review.noise_example` from this directory.

```python
from spidercat import match_circuit
from spidercat.simulate import SimulationInfo

info = SimulationInfo.init("spider-cat", 12, 2, 0.001, 1, "Z")
case = match_circuit(info)
tail = case.kernel.weight_distribution(case.rates, threshold=2)
print(tail.acceptance_probability)  # 0.9818304184532363
print(tail.probability_above(2))    # 9.249100372955665e-08
```

### Working from a graph

Given a graph DEM, `compute_detector_kernel(dem)` describes every edge subset that
flips zero detectors, including the empty set and faults with no boundary effect.
Use `evaluate` to sum their probabilities by boundary mask. This example uses
the saved 12-leg spider and independent edge faults at probability 0.001.

```python
from spidercat import build_graph_dem, compute_detector_kernel
from spidercat.circuit_extraction import expand_graph_and_forest
from spidercat.spanning_tree import inject_root_nodes
from spidercat.utils import load_solution_triplet

graph, forest = expand_graph_and_forest(*load_solution_triplet(12, 2, 1))
roots = inject_root_nodes(graph, forest)
dem = build_graph_dem(graph, forest, root=roots)
kernel = compute_detector_kernel(dem)
result = kernel.evaluate(0.001)

print(1 << kernel.dimension)           # 268435456 accepted edge subsets
print(result.acceptance_probability)   # about 0.98119
print(len(result.joint_probabilities)) # 4096 boundary masks
print(result.conditional_probabilities[3])  # only marks 0 and 1 flipped, given acceptance
```

Bit `i` refers to node `dem.mark_nodes[i]`. Entry `m` of `joint_probabilities` is
$P(Dx=0, [Lx]=[m])$ at the class representative and zero at its complement.
Masks are always combined modulo the all-output cat stabilizer. The lighter mask receives the combined
mass, with ties resolved by the smaller integer. Reuse the kernel with a scalar,
a vector in `dem.edges` order, or an edge-to-probability dictionary.

The cycle detectors vanish exactly on internal cuts. Fixing the root on side
zero counts each cut once. A boundary bit equals the side of its marked vertex
XOR its boundary-edge fault. The evaluator sums over vertex sides locally, using
$p_e$ for a fault and $1-p_e$ for its absence. Overlapping configurations are
counted exactly once. The dense output has $2^n$ entries for $n$ legs. The
default `max_factor_bits=22` limits each intermediate product and the output
to $2^{22}$ entries. Raise it only when the larger tables fit in memory.

For small graphs, `kernel.iter_faults()` yields every `(edge_mask, boundary_mask)`
pair. Bit `j` of the edge mask refers to `dem.edges[j]`. Enumeration takes
$2^{|V|-1+n}$ steps. The filtered `compute_boundary_fault_table` used for
weight optimization omits some of these configurations.

For an **approximate** detector-free Stim model, use
`result.to_independent_stim_dem()`. Each nonzero output mask becomes an
independent error with its conditional probability. Stim may fire several
together. Use the table itself when the exact categorical distribution matters,
and keep the acceptance probability separately. The local model assumes
independent graph edges and leaves inter-spider CNOT correlations to the caller.
