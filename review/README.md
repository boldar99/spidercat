# SpiderCat · Offline review

**Start with [the flag heatmap](../plots/flag_heatmap.pdf) and
[the CNOT heatmap](../plots/cnot_heatmap.pdf).** Pick `n = 100` in the
second panel. At `t = 9` the preparation uses 68 flags and 235 CNOTs.
At `t = 10` it uses 71 and 241. At `t = 11` the cell is gray, although
a [separate 82-flag circuit](examples/README.md) passed the same checks.
Understanding that last distinction is the main reason to read the guide.

All explanations, examples, figures and source links in these chapters
are local. You can read them in any text editor. Running the code is optional.

## Reading order

| Chapter | Question to answer | Where to look in the code |
|---|---|---|
| [1 · Generation](01-generation.md) | Why did the printed row look wrong and why could a run appear stuck? | [generate.py](../spidercat/generate.py), [graphs_circular.py](../spidercat/graphs_circular.py) |
| [2 · Marking](02-marking.md) | Why does splitting a cycle work at 9 and what changes at 10? | [markings.py](../spidercat/markings.py), [tests](../tests/test_markings.py) |
| [3 · Verification](03-verification.md) | What does passing the checker actually mean? | [verify.py](../spidercat/verify.py), [negative tests](../tests/test_verify.py) |
| [4 · Results](04-results.md) | Which gaps are worth investigating and how do I reproduce the counts? | [visualise.py](../spidercat/visualise.py), [all cells](coverage.csv) |

For a short review, read the first worked example in chapter 1, the
odd and even constructions in chapter 2, then the first section of
chapter 3. For a line-by-line review, follow the commits below.

## Local history

The review branch `codex/spidercat-offline-review` starts at `1675baf1`.
That existing commit contains the periodic LCF search, shared cubic
graphs and cut repair. It is the baseline for the changes below.

| Commit | Review focus |
|---|---|
| `4cff169a` | Girth filter and three new cubic witnesses. Compare the two choices on 30 vertices. |
| `11af024e` | Exact counts, branch constraints, forest certificates, edge orientation and API migration in the [demo](../notebooks/demo.ipynb). |
| `8cadf214` | Construct graph and marking together, limit restarts and dispatch one cell at a time. |
| `32a6bd5c` | Direct verification, six-qubit wiring and cache-hit checks. |
| `a36d4485` | Filled and refreshed assets at 4, 6 and 7. Inspect one [Stim file](../spidercat/assets/circuits/cat_state_t7_n24_p1.stim) and its [JSON](../spidercat/assets/circuits_data/cat_state_t7_n24_p1.json). |
| `fd331e7d` | Thresholds 8 and 9 with tests on saved graphs. |
| `b3899efe` | Thresholds 10 and 11. Compare [100 data qubits at 10](../spidercat/assets/circuits/cat_state_t10_n100_p1.stim) with [88 at 11](../spidercat/assets/circuits/cat_state_t11_n88_p1.stim). |
| `6e8da2d1` | Standalone plots, direct CNOT counting and tests. |
| `f7b0bd98` | Snapshot of all cells and two checked preparations above target. |
| Final guide commit | This index and the four chapters. |

In a Git checkout, the following commands keep the generated assets
out of the first code review. They compare committed revisions only.

```sh
git log --reverse --oneline 1675baf1..codex/spidercat-offline-review
git diff 1675baf1..codex/spidercat-offline-review -- 'spidercat/*.py' tests
git show 11af024e -- spidercat/markings.py
git show 32a6bd5c -- spidercat/verify.py
```

## Running the checks offline

From the project root, use the existing `qec` environment on the
workstation. A different machine needs the dependencies installed
in advance. The [project metadata](../pyproject.toml) lists the project
requirements. The archive contains the source and data, without a
Python environment or benchmark database.

```sh
conda activate qec
export MPLBACKEND=Agg
python -m unittest discover -s tests
python -m spidercat.verify spidercat/assets/circuits/cat_state_t7_n24_p1.stim --n 24 --t 7
```

The isolated branch has 28 tests. The first eight changes were tested
individually from clean exports. A separate run checked the 815 saved
circuits and both examples against the verifier. The recorded counts
and file hashes are in [coverage.csv](coverage.csv) and the
[examples note](examples/README.md).

The review run used Python 3.14.10, NetworkX 3.7, python-sat 1.9.dev25
with CaDiCaL 1.9.5 and Glucose 4.2, Stim 1.17.dev1793242987, Joblib 1.6.0,
NumPy 2.5.5, Qiskit 2.6.3, pandas 3.0.6, Matplotlib 3.11.2 and seaborn
0.13.2. These versions describe the environment used for testing.

**Read before regenerating.** `python -m spidercat.generate` can write
new assets and search for unresolved cases. `--verify` adds checks
to that operation. For a read-only review use the single-file checker
or the loop in [chapter 4](04-results.md). The stochastic search is
not guaranteed to rediscover the same graph.
