# Two preparations above the flag target

Both examples pass the same no-spread check as the main grid. The generator
only promotes circuits at its computed flag target into the sweep. Keeping
these pairs here also prevents the plotting code from counting either one.

| Requested (n, t) | Target flags | Used flags | CNOTs | Cubic vertices | Files |
|---|---:|---:|---:|---:|---|
| (55, 9) | 38 | 39 | 132 | 76 | [Stim](cat_state_t9_n55_p1_39flags.stim) · [Graph](cat_state_t9_n55_p1_39flags.json) |
| (100, 11) | 73 | 82 | 263 | 162 | [Stim](cat_state_t11_n100_p1_82flags.stim) · [Graph](cat_state_t11_n100_p1_82flags.json) |

For (55, 9), the target would use 74 vertices. Using 76 costs one more
flag because each pair of extra cubic vertices adds three edges and two
vertices to the expression `E − V + 1`. The second example uses 18 more
vertices than the 144-vertex target. These give achievable upper bounds.
Whether fewer flags suffice remains open in this search.

From the project root, check the exact files with

```sh
python -m spidercat.verify review/examples/cat_state_t9_n55_p1_39flags.stim --n 55 --t 9
python -m spidercat.verify review/examples/cat_state_t11_n100_p1_82flags.stim --n 100 --t 11
```

The second check can take longer because it visits connected sets through
nine vertices and runs a nonlocal cut solver.

## SHA-256 of the checked Stim files

```text
6aa8fe4c15c03f17ca09acece6f8cac03df06515c2692e52af1eb6d1a0c360b0  cat_state_t9_n55_p1_39flags.stim
7ff7a2d3334cb93af9b015ba84b675bf2f0ff8afc11966cb863f9267254ea64e  cat_state_t11_n100_p1_82flags.stim
```
