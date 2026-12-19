# 4 · Reading and reproducing the results

[Review index](README.md) · [Previous — Verification](03-verification.md)

Open the [flag counts](../plots/flag_heatmap.pdf) and
[CNOT counts](../plots/cnot_heatmap.pdf) side by side.
The [coverage table](coverage.csv) contains one record for every
`(n, t)` in the plotted rectangle. Its 1,078 rows include 815 saved
preparations, 233 cells ruled out by the current order filter and 30
unresolved targets. Every saved preparation passed the no-spread check.

## How far did the sweep get?

The CLI sweep covers `t = 4…11`. The plots and review also include the
existing `t = 1…3` files. Each row has 98 possible data sizes.

| Requested t | Saved | Order filtered | Unresolved | Flags / CNOTs at n = 100 |
|---:|---:|---:|---:|---:|
| 1 | 98 | 0 | 0 | 1 / 101 |
| 2 | 98 | 0 | 0 | 18 / 135 |
| 3 | 98 | 0 | 0 | 35 / 169 |
| 4 | 98 | 0 | 0 | 43 / 185 |
| 5 | 97 | 1 | 0 | 51 / 201 |
| 6 | 90 | 8 | 0 | 56 / 211 |
| 7 | 86 | 12 | 0 | 61 / 221 |
| 8 | 66 | 32 | 0 | 65 / 229 |
| 9 | 58 | 39 | 1 | 68 / 235 |
| 10 | 14 | 67 | 17 | 71 / 241 |
| 11 | 12 | 74 | 12 | — |

**At n = 100**, the highest saved target is `t = 10`. There is also
a checked `t = 11` example with 82 flags, nine above the computed target.
**At t = 11**, the two uncapped target examples are `n = 87, 88`. Each
uses 64 flags. The other ten saved entries on that row are small
circuits for which `effective_T < t`. The search stops at 11. This
does not establish a mathematical maximum.

### Which gaps merit more search?

* `t = 9` has one unresolved target, `n = 55`.
* `t = 10` has 17, at `n = 81…89` and `92…99`.
* `t = 11` has 12, at `n = 89…100`.

These are the cells where the current order test permits further work
but there is no saved target preparation. A fresh run may take a
different search path. For other empty cells, increasing the retry
budget alone cannot bypass the filter. At `(26, 7)` the target gives
48 edges, 32 vertices and girth at least eight. The order-32 gap is
encoded in [graph_exists_with_girth](../spidercat/utils.py). Relaxing
the flag target or changing the construction is a separate question.
An order filter applies to the particular graph family employed here.

The [two higher-flag examples](examples/README.md) are stored separately.
For `(55, 9)` the available circuit has 39 flags instead of 38. For
`(100, 11)` it has 82 instead of 73. The gray cells therefore say
something precise about the selected directory and budget.

## What each PDF measures

[load_circuit_metrics](../spidercat/visualise.py) requests the exact
`cat_state_t{t}_n{n}_p1.stim` filename for each cell. There is no
simulation data join. The first panel covers 3–50 and the second
51–100, with one shared color scale per metric. Gray denotes a missing
file. A printed zero denotes a saved circuit with zero flags.

* Flags equal `circuit.num_qubits − n` for these densely numbered
  single-tree circuits. Each also has that many detectors.
* [get_num_cnots](../spidercat/utils.py) flattens repeats and counts
  every pair of CX targets. For example, `CX 0 1 0 2` counts twice.
  All 815 files satisfy `CNOTs = n − 1 + 2 × flags`, an independent
  consistency check on the counts.
* The plotted count is the resource use of a particular saved file.
  It carries no statistical error bars or claim of optimality. The
  density-derived `target_flags` is the generator's target. Calling
  a function `minimum_number_of_flags` cannot establish a lower-bound
  theorem for every threshold.

To rebuild both plots from the project root, use

```sh
python -m spidercat.visualise --circuit-heatmaps --max-n 100 --max-t 11
```

This overwrites the two resource PDFs. The original comparison in
`plots/cx_heatmap.pdf` remains separate. PDF timestamps and font
metadata can change between renders. Compare the cell counts across renders. [test_visualise.py](../tests/test_visualise.py) checks missing
files, zero flags, the single-tree filter, repeated gates and output
without benchmarks.

## Check the snapshot with only standard Python

The table records exact file hashes, counts and each check result.
`order_filtered` means the target graph order fails the implementation's
girth filter. `unresolved` means the file is missing and that filter
passes. Neither label identifies a historical solver timeout by itself.
Missing rows leave measured fields blank.

Run this from the project root to check the local files against the
recorded bytes without installing scientific Python packages.

```python
import csv
import hashlib
from collections import Counter
from pathlib import Path

rows = list(csv.DictReader(Path("review/coverage.csv").open()))
counts = Counter(row["status"] for row in rows)
assert counts == {"saved": 815, "order_filtered": 233, "unresolved": 30}
for row in rows:
    n, t = int(row["n"]), int(row["t"])
    path = Path(f"spidercat/assets/circuits/cat_state_t{t}_n{n}_p1.stim")
    if row["status"] != "saved":
        assert not path.exists(), path
        continue
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"], path
    assert row["no_spread"] == "pass"
    assert row["flags"] == row["target_flags"] == row["detectors"]
    assert int(row["cnots"]) == n - 1 + 2 * int(row["flags"])
print(counts)
```

This checks file identity and consistency of the report. To repeat the
actual no-spread checks with the project dependencies installed, run the
following in the same Python session. This loop only reads the saved
files and deliberately skips the missing cells.

```python
import stim
from spidercat.verify import verify_preparation

for row in rows:
    if row["status"] == "saved":
        n, t = int(row["n"]), int(row["t"])
        path = f"spidercat/assets/circuits/cat_state_t{t}_n{n}_p1.stim"
        verify_preparation(stim.Circuit.from_file(path), n, t)
print("Checked all saved preparations")
```

## Suggested challenges for a code review

1. Compare `(25, 7)`, `(26, 7)` and `(27, 7)`. Explain the 16,
   blank, 18 pattern before looking at the order filter.
2. At `(100, 10)`, try placing two four-vertex components side by
   side. Identify which eight-vertex tree breaks the forest argument.
3. Contrast the failure of an unflagged four-qubit circuit with removing
   a detector from the six-qubit example. Which gives a spreading fault,
   and which invalidates the checking assumptions?
4. Decide whether the 82-flag example should ever be displayed in a
   plot of target counts. A separate plot of best available circuits
   would answer a different question.
