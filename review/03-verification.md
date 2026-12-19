# 3 · What the checker certifies

[Review index](README.md) · [Previous — Marking](02-marking.md) · [Next — Results](04-results.md)

## The question a distance calculation has to answer

Let `w` be the number of faults, `D` the detected parity events, and
`x` the binary mask of flipped output bits. The all-X operator stabilizes
the cat state, so complementary masks describe the same bit-flip effect.
Define `weight(x) = min(popcount(x), n − popcount(x))`.

For each `1 ≤ w ≤ t` the required implication is

```text
D is empty   ⇒   weight(x) ≤ w.
```

For example, at `n = 10` a single accepted fault that flips one bit is
allowed. One that flips nine bits is equivalent to a single flip. One
that flips three bits violates the condition. A detector event rejects
the run before the output is used.

This explains two choices in the code.

* The maximum folded output weight is `floor(n/2)`. When `w` reaches
  that value the inequality is automatic. All nontrivial checks fit
  in `T = min(t, floor(n/2) − 1)`. At `n = 3` this leaves only the
  ideal and wiring checks.
* An ordinary detector-distance query looking for *any* undetected
  logical flip would also count the allowed one-bit example. Feeding
  these preparations directly into that query could return distance one
  even when they pass the no-spread test. No QEDist result is claimed.
  A cross-check with another solver would need the weight-dependent
  failure predicate above and the same fault locations.

## Trace the checker from the Stim file

[verify.py](../spidercat/verify.py) takes the actual preparation gates
as input. It does not load the graph JSON, trust the solver's hints or
infer verification from a flag count. The generation and checking paths
do share the [nonlocal cut routine](../spidercat/nonlocal_cut.py).
Keep that shared dependency in mind when assessing independence.

1. **Wiring.** `_wire_graph` tracks a live output port for each active
   qubit. An initial H starts the root. A CNOT targeting a fresh wire
   fans out the bit. Targeting a live wire joins two branches into a
   parity check and closes that target. It must subsequently be measured.
   The data ports must be exactly `0…n−1`. Each measured flag must be
   covered by a single-record detector.
2. **Ideal state.** `_check_ideal` uses a Stim tableau simulation. It
   checks expectation +1 for the all-X stabilizer and each `Z₀ Zᵢ`,
   plus a zero ideal flag record. An ideal state by itself says nothing
   about propagation under faults.
3. **Small circuits.** At `n ≤ 6` or `T ≤ 1`, `_check_small` adds
   preparation, H, two-qubit and measurement faults. Measuring the
   output relative to bit zero gives the mask modulo complement. Stim
   supplies detector and observable signatures. Identical signatures
   cancel in pairs under XOR, so the checker enumerates combinations
   of distinct signatures through `T`. A zero syndrome with folded
   weight above the fault count raises an explicit spread error.
   The small probability in the model exposes fault mechanisms. No
   Monte Carlo sampling or physical error-rate estimate is involved.
4. **Graph circuits.** `_check_cuts` suppresses the initial split and
   degree-two output junctions. Each output adds one mark to its
   resulting edge. The reduced graph must be connected, cubic and of
   girth greater than `T`, with at most two marks on any edge.
5. **Both kinds of cut.** PySAT looks for a partition crossing at most
   `T` edges with a cycle on each side. Each side must contain a
   nonempty subset with internal minimum degree two, equivalent to
   containing a cycle. If there is no such partition, every relevant
   cut has a forest side. The checker grows all connected sets up to
   size `T − 2` and counts touched marks directly. The girth test makes
   each such set a tree. The [tree bound](02-marking.md) adds across
   disconnected components of a forest.

## Why the graph represents spread

For this single-root H/CX preparation, following an X flip through a
CNOT on the control flips both outgoing copies. An X on the target
continues on the target. Thus an X on either output or both can be
represented by a flip on a port of the copy junction. A flipped parity
measurement can be charged to the check wire. A Z component changes
the relative phase of the two cat branches and a residual phase can be
represented on one output. When X errors remain, that phase can share
one of their supports.

With no detector event, the propagated bit labels on joined wires agree
except at the charged faults. Separating the two labels cuts at most
one wire per fault. The marked outputs count how many data bits lie on
a side. Charging boundary marks to that side gives an upper bound.
An isolated flipped output along a wire costs a fault itself. The local
tree bounds and exclusion of nonlocal cuts keep the smaller output
weight within the budget. This reduction depends on the restricted
wiring and postselection model.

## Review the failure cases

Open [test_verify.py](../tests/test_verify.py) and the
[six-qubit circuit](../spidercat/assets/circuits/cat_state_t7_n6_p1.stim).

* `unflagged_cat(4)` prepares the correct state but fails at weight one.
* The six-qubit helper now places data on 0–5 and measures flags 6 and 7.
  Removing the last detector breaks the wiring contract. The same
  negative test runs on a large preparation.
* A cached faulty file is checked even when no JSON exists. The
  higher-threshold tests also exercise fresh generation in temporary
  directories.

A structural rejection means the certificate cannot be applied. It may
indicate unsupported wiring or failure of a sufficient graph condition.
Only an explicit fault witness establishes a particular spreading fault.
Passing here covers the supported ideal single-tree preparation model.
It makes no claim about arbitrary multi-root circuits, correlated
hardware errors, performance after coupling to another circuit, a
generic code distance, or global optimality of the number of flags.

## Recheck a file without generating anything

Run from the project root in the prepared Python environment.

```sh
python -m spidercat.verify spidercat/assets/circuits/cat_state_t7_n24_p1.stim --n 24 --t 7
python -m spidercat.verify spidercat/assets/circuits/cat_state_t10_n100_p1.stim --n 100 --t 10
```

The expected success message for the second command is
`Verified no spread through t=10 for n=100`. For checking only saved
files, use the verifier. `python -m spidercat.generate --verify` also
tries to **generate missing cells** and may write files.
