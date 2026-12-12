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

The algorithm finds the best sequence of non-overlapping rectangles within
each horizontal strip, then chooses a disjoint set of strips. It repeats
the search vertically if some cells remain unused and keeps the higher
score. Prefix sums count ingredients and each cut respects both the minimum
per ingredient and the maximum area. This is a deterministic heuristic.
A layout that cannot be split into full-width or full-height strips may
score higher.
