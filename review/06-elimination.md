# 6 · From a detector kernel to an exact probability

[Start with the API and the twelve-leg example](05-noise.md). For a code review, open [detector_kernel.py](../spidercat/detector_kernel.py) beside [the elimination routines](../spidercat/_elimination.py).

## What does a kernel element represent?

Number the m edges including the n boundary edges. A binary vector x specifies precisely which edges failed. Write D for the detector matrix and H for the raw map from edges to boundary flips. Both use XOR arithmetic.

```text
accepted pattern          D x = 0
raw output mask           y = H x
folded class             [y] = {y, complement(y)}
folded weight             b = min(number of ones, number of zeroes)
atomic weight             k = number of ones in x
```

Every distinct x has a probability. Multiply p for each fired edge and 1 − p for each unfired edge, using that edge's own p. For a class C, add the probabilities of all x with clear detectors and output in C. That is its joint mass J(C). Summing J over all classes gives A, the acceptance probability. Conditional probabilities are J(C) / A. If A is zero, the conditional distribution is undefined and requesting it raises an error.

`iter_faults()` traverses these x in Gray-code order. Each step toggles one generator. There is no rejection and no duplicate x. A uniformly random generator assignment would sample the kernel uniformly. It would generally give the wrong physical probabilities.

## A triangle you can check by hand

Take a triangle with one detector reading all three edges. Set the edge probabilities on AB, AC and BC to 0.1, 0.2 and 0.3. Ignore boundary faults for this example. Pin vertex A to zero.

```text
           A = 0
          /     \
     0.1 /       \ 0.2
        /         \
       B --------- C
            0.3
```

A fault occurs where endpoints have different values. Every cycle crosses a cut an even number of times. Conversely, if every cycle has even fault parity, XOR the edge faults on a path from A to each vertex. Choosing a different path changes the parity by a cycle, hence gives the same answer. This constructs the unique assignment with A pinned.

| B | C | Fired edges | Probability |
|---:|---:|---|---:|
| 0 | 0 | none | 0.9 × 0.8 × 0.7 = 0.504 |
| 0 | 1 | AC, BC | 0.9 × 0.2 × 0.3 = 0.054 |
| 1 | 0 | AB, BC | 0.1 × 0.8 × 0.3 = 0.024 |
| 1 | 1 | AB, AC | 0.1 × 0.2 × 0.7 = 0.014 |

Acceptance is 0.596. If B is the bit of interest, summing C gives the two masses 0.558 and 0.038. Thus P(B = 1 given acceptance) is 0.038 / 0.596. This is a vertex-side marginal before any cat folding. A one-leg folded cat would have only the identity class.

## Variable elimination is the same sum in a different order

For the triangle, first combine just the two factors touching C. Write the result as a function of B.

```text
g(B) = sum over C of f_AC(0,C) × f_BC(B,C)
g(0) = 0.8 × 0.7 + 0.2 × 0.3 = 0.62
g(1) = 0.8 × 0.3 + 0.2 × 0.7 = 0.38
A    = 0.9 × 0.62 + 0.1 × 0.38 = 0.596
```

Every factor the sum touched can now be discarded. If C had four remaining neighbours, the replacement would be a table indexed by those four bits. Keeping that joint table preserves their correlations. In the code each binary variable is an axis. Missing axes broadcast. Multiplying means multiplying matching entries, and eliminating a variable means summing its axis.

The planner picks a minimum-degree hidden vertex, breaking ties by index, and joins its remaining neighbours into a clique. The clique records the dependencies the new factor can have. Two plans are saved for reuse. The dense plan keeps output variables throughout. The other eliminates only internal bits with the output already fixed, counted or summed away. These greedy orders need not be optimal.

## Where the boundary enters

For a mark at vertex v, the parity along the root path telescopes to its side s. If the boundary edge fires with bit e, the output bit is y = s XOR e. Its local probability table is

| Vertex side | y = 0 | y = 1 |
|---:|---:|---:|
| 0 | 1 − p | p |
| 1 | p | 1 − p |

There are four useful ways to use this tiny table.

1. **Acceptance.** Sum each row over y. Both sums are one, so boundary factors disappear.
2. **Dense output.** Keep y as another binary axis. At the end merge complementary entries. This gives every labelled class.
3. **Specified mask.** Choose the column requested by the mask. Repeat for its complement and add the two answers. The listed labels survive, while no output axis needs storage.
4. **Weight.** Regard column y as the coefficient of z to power y. For side zero the polynomial is (1 − p) + p z. Multiplication adds exponents, so it counts the number of output ones. Adding probabilities over internal sides works coefficient by coefficient.

For the fourth method, `_convolve` multiplies count polynomials. `Factor.legs` tells us how many outputs contribute at this stage. At the very end, counts j and n − j go to the same weight. An even tie contributes once.

## Why pooling the failure bin is exact

Suppose n = 12 and t = 2. Six processed legs with five ones and one zero could finish with eleven ones and one zero. The final folded weight would be one. Discarding a partial result as soon as the count of ones exceeds two would lose this contribution.

With six processed legs and three ones, both counts are already three. Adding more legs cannot reduce either count. This outcome must end in failure. When r legs have been processed, keep individual counts j where j ≤ t or r − j ≤ t. Pool the rest in the absorbing bin labelled −1 in `bins()`. Once a product contains this bin, it stays there. This uses at most 2t + 3 entries during contraction and t + 2 entries at the end. Every atomic fault order is included.

For a numerical reason to compute the tail directly, see [the rare-tail test](../tests/test_kernel_weights.py). Eight independent boundary faults at p = 10⁻⁹ give a probability about 7 × 10⁻³⁵ of weight four. Subtracting a rounded success probability from one can return zero.

## Drawing accepted samples

In the triangle calculation we already had the full table for B and C before summing C. Divide the row for C = 1 by the row sum, separately for each B. This gives P(C = 1 given B and acceptance). Save it. Draw B using its final marginal, then C using the saved conditional.

`sample_accepted` applies this recipe in reverse elimination order. It then draws independent boundary faults, XORs them into the sampled vertex sides and folds each row. Each neighbour needed at a step has already been drawn. The sampler skips impossible conditioning assignments and refuses zero overall acceptance. See [the deterministic and statistical checks](../tests/test_kernel_sampling.py).

## Memory before you run

```python
print(kernel.dense_factor_bytes())            # largest dense product
print(kernel.factor_bytes())                  # full weight histogram
print(kernel.factor_bytes(threshold=2))       # pooled tail
print(kernel.factor_bytes(fixed_mask=True))   # one orientation
```

With h binary axes and q count bins the product has 8 × 2^h × q bytes of float64 values. The byte counts below describe a single product for the archived layout. Several products, sums and temporary arrays can coexist.

| n | t | Dense | Histogram | Threshold | Fixed mask |
|---:|---:|---:|---:|---:|---:|
| 12 | 2 | 64 KiB | 768 B | 448 B | 64 B |
| 24 | 5 | 4 GiB | 30 KiB | 26 KiB | 2 KiB |
| 50 | 5 | 8 EiB | 3.19 MiB | 832 KiB | 64 KiB |
| 100 | 5 | 2^119 B | 1.58 GiB | 208 MiB | 16 MiB |
| 100 | 7 | 2^129 B | 60 GiB | 17 GiB | 1 GiB |

The default dense guard is `max_factor_bits=22`, or 32 MiB per product. The other methods default to `max_factor_bytes=64 << 20`. These are separate guards. The sampler additionally stores conditional tables and a Boolean shots-by-n result. Its batch size limits scratch space. For rejection sampling the unpacked detector and output buffers cost roughly batch_size × (d + n) bytes, plus the simulator and accepted copies.

The current n = 100, t = 5 circuit ran in about 1.5 seconds after planning, with a process peak of about 787 MiB on this workstation. The matched run at p = 0.001 gave acceptance 0.8084165747 and conditional failure 1.45381257 × 10⁻¹¹. This case needs an explicit increase to the per-factor budget.

```python
from spidercat import match_circuit
from spidercat.simulate import SimulationInfo

info = SimulationInfo.init("spider-cat", 100, 5, 0.001, 1, "Z")
case = match_circuit(info)
result = case.kernel.weight_distribution(case.rates, threshold=5, max_factor_bytes=256 << 20)
print(result.acceptance_probability, result.probability_above(5))
```

Older archived circuits, saved construction graphs and different elimination orders can have different costs at the same n and t. See [the full memory survey](noise-memory.csv) for this checkout. Continue with [cutoffs and approximate models](07-approximations.md).
