# Hash Code — Pizza

Run from the repository root with Python 3 and NumPy.

```sh
python -m pip install numpy
python app.py files/input/example.in -o example.out
python -m unittest -v
```

With no arguments the solver reads `files/input/small.in` and overwrites
`output.in`. Each submission starts with the slice count, followed by one
inclusive, zero-based `row1 col1 row2 col2` rectangle per line, as in
[pizza.pdf](pizza.pdf). The example covers all 15 cells.

Write a submission to a path distinct from the input. The output is first
written to a temporary file in the same directory and then replaced, so a
failed write leaves the previous answer intact.

## Choosing a search

```sh
python app.py files/input/big.in --fast -o fast.out
python app.py files/input/big.in -o mixed.out
python app.py files/input/big.in --refine 12 -o refined.out
```

All modes try horizontal and vertical partitions and keep the better score.
The results below are covered cells on the bundled examples.

| Input | Cells | `--fast` | Default | `--refine 12` |
| --- | ---: | ---: | ---: | ---: |
| example | 15 | 15 | 15 | 15 |
| small | 42 | 42 | 42 | 42 |
| medium | 50,000 | 49,535 | 49,927 | 49,948 |
| big | 1,000,000 | 859,648 | 934,923 | 939,968 |

- `--fast` partitions the pizza into strips. Every cut in a strip spans its
  full height. Prefix sums count ingredients and a rolling score array avoids
  storing decisions for strips that are never used.
- The default search also allows one-row and two-row slices in the same
  strip. Its dynamic program tracks how far each row has been filled. A
  slice can span both rows when their ends line up. Only states within one
  maximum slice width of each other are needed. For unusually large inputs
  the solver falls back to simple strips if the extra score and decision
  arrays would exceed 40 MiB or a width needs more than one byte.
- `--refine N` spends additional time improving the selected orientation.
  In each round it tries adjacent row pairs, first at even and then at odd
  offsets. A rectangle crossing a pair boundary is locked. The solver
  accepts only strict improvements and stops when a round adds no cells.

These are deterministic heuristics. The row-pair subproblem is solved
exactly, but a different arrangement of strips can still improve the
overall result. The tests compare the pair scores with an exhaustive
enumeration of all 256 two-by-four pizzas for three sets of constraints.
