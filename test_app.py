import tempfile
import unittest
from pathlib import Path

import numpy as np

from app import construct_output_file, read_input_file, solve


class SolverTest(unittest.TestCase):
    def assert_solution(self, pizza, minimum, limit):
        original = pizza.copy()
        score, slices = solve(pizza, minimum, limit)
        np.testing.assert_array_equal(original, pizza)
        used = np.zeros(pizza.shape, dtype=bool)
        for r, c, bottom, right in slices:
            self.assertTrue(0 <= r <= bottom < pizza.shape[0])
            self.assertTrue(0 <= c <= right < pizza.shape[1])
            region = np.s_[r:bottom + 1, c:right + 1]
            self.assertFalse(used[region].any())
            used[region] = True
            cells = pizza[region]
            self.assertLessEqual(cells.size, limit)
            for ingredient in (0, 1):
                self.assertGreaterEqual((cells == ingredient).sum(), minimum)
        self.assertEqual(score, int(used.sum()))
        return score, slices

    def test_example_and_format(self):
        pizza, _, _, minimum, limit = read_input_file("files/input/example.in")
        score, slices = self.assert_solution(pizza, minimum, limit)
        self.assertEqual(score, 15)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp, "submission")
            construct_output_file(slices, out)
            lines = out.read_text().splitlines()
            self.assertEqual(int(lines[0]), len(slices))
            self.assertEqual([tuple(map(int, x.split())) for x in lines[1:]], slices)

    def test_edges(self):
        for array in (np.array([[1, 0, 1, 0]]), np.array([[0], [1], [1], [0]])):
            self.assertEqual(self.assert_solution(array, 1, 2)[0], 4)
            self.assertEqual(self.assert_solution(array, 2, 3), (0, []))
        self.assertEqual(self.assert_solution(np.ones((3, 5)), 1, 6), (0, []))

    def test_different_sizes_and_constraints(self):
        rng = np.random.default_rng(42)
        for rows, cols in [(3, 7), (7, 3), (9, 8)]:
            pizza = rng.integers(0, 2, (rows, cols))
            for minimum, limit in [(1, 3), (2, 7), (3, 9)]:
                self.assert_solution(pizza, minimum, limit)

    def test_invalid_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "broken")
            for invalid in ("TX", "M", "TT\nMT"):
                path.write_text("1 2 1 4\n" + invalid)
                with self.assertRaises(ValueError):
                    read_input_file(path)


if __name__ == "__main__":
    unittest.main()
