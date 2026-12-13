import io
import tempfile
import unittest
from contextlib import redirect_stderr
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app import (
    AmazingPizza,
    _fill_gaps,
    _gap_selection,
    construct_output_file,
    pair_scores,
    partition,
    read_input_file,
    refine_pairs,
    solve,
    strip_scores,
)


def exhaustive_score(board, minimum, limit):
    """Small independent oracle over all possible sets of disjoint cuts."""
    height, width = board.shape
    valid = []
    for r in range(height):
        for c in range(width):
            for bottom in range(r, height):
                for right in range(c, width):
                    part = board[r:bottom + 1, c:right + 1]
                    if part.size > limit or not minimum <= part.sum() <= part.size - minimum:
                        continue
                    mask = sum(
                        1 << (i * width + j)
                        for i in range(r, bottom + 1)
                        for j in range(c, right + 1)
                    )
                    valid.append((mask, part.size))

    @lru_cache(None)
    def search(used):
        return max((area + search(used | mask) for mask, area in valid if not used & mask), default=0)

    return search(0)


class SolverTest(unittest.TestCase):
    def assert_solution(self, pizza, minimum, limit, **options):
        original = pizza.copy()
        score, slices = solve(pizza, minimum, limit, **options)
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
        for invalid in (np.array([1, 0]), np.array([[0, 2]]), np.array([[1, np.nan]])):
            with self.assertRaises(ValueError):
                solve(invalid, 1, 2)

    def test_exact_cuts_across_strip_boundaries(self):
        cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
        for pizza in (cross, 1 - cross):
            for limit in (2, 3):
                self.assertEqual(self.assert_solution(pizza, 1, limit)[0], 8)
        rng = np.random.default_rng(42)
        for _ in range(12):
            board = rng.integers(0, 2, size=(3, 4))
            for minimum, limit in ((1, 3), (2, 5), (2, 7)):
                expected = exhaustive_score(board, minimum, limit)
                for pizza in (board, board.T):
                    self.assertEqual(self.assert_solution(pizza, minimum, limit)[0], expected)

    def test_compatible_gap_cuts_can_outweigh_the_largest_rectangle(self):
        large = (6, (0, 1, 1, 3))
        left, right = (4, (0, 0, 1, 1)), (4, (0, 3, 1, 4))
        self.assertEqual(list(_gap_selection(iter([large, left, right]))), [left, right])
        board = np.tile([0, 1], (10, 30))
        # More than 256 candidates trigger the streaming fallback.
        score, slices = _fill_gaps(board, 1, 2, 0, [])
        self.assertEqual(score, board.size)
        self.assertEqual(len(slices), board.size // 2)
        self.assertEqual(len({(r, c) for r, left, _, right in slices for c in range(left, right + 1)}), board.size)

    def test_large_pizza_can_fill_gaps_without_replacing_existing_cuts(self):
        board = np.array([[int(v) for v in row] for row in (
            "011110101", "110111010", "110000100",
            "110101011", "001111001", "100000110",
        )])
        initial = max(partition(board, 1, 2)[0], partition(board.T, 1, 2)[0])
        self.assertEqual(initial, 48)
        filled = self.assert_solution(board, 1, 2)
        self.assertEqual(filled[0], 50)
        self.assertGreaterEqual(self.assert_solution(board, 1, 2, refine=2)[0], filled[0])

    def test_different_sizes_and_constraints(self):
        rng = np.random.default_rng(42)
        for rows, cols in [(3, 7), (7, 3), (9, 8)]:
            pizza = rng.integers(0, 2, (rows, cols))
            for minimum, limit in [(1, 3), (2, 7), (3, 9)]:
                self.assert_solution(pizza, minimum, limit)

    def test_pair_scores_match_every_two_by_four_pizza(self):
        # Evaluate 256 boards in one pass. Ignore starts between boards.
        boards = ((np.arange(256)[:, None] >> np.arange(8)) & 1).reshape(256, 2, 4)
        matrix = boards.reshape(-1, 4)
        prefix = np.pad(matrix.cumsum(1), ((0, 0), (1, 0)))
        for minimum, limit in ((1, 3), (2, 4), (1, 5)):
            scores, _ = pair_scores(prefix, minimum, limit)
            expected = [exhaustive_score(board, minimum, limit) for board in boards]
            np.testing.assert_array_equal(scores[::2], expected)

    def test_mixed_rectangles_win_in_both_orientations(self):
        pizza = np.array([[0, 0, 0, 0, 1], [1, 0, 1, 0, 1]])
        for board in (pizza, pizza.T):
            self.assertEqual(solve(board, 1, 3, fast=True)[0], 8)
            self.assertEqual(self.assert_solution(board, 1, 3)[0], 9)

    def test_long_rows_and_rotations(self):
        rng = np.random.default_rng(2026)
        for width in (21, 53, 137):
            for minimum, limit in ((1, 5), (3, 10), (6, 14)):
                board = rng.integers(0, 2, size=(2, width), dtype=np.uint8)
                score, _ = self.assert_solution(board, minimum, limit)
                self.assertGreaterEqual(score, solve(board, minimum, limit, fast=True)[0])
                self.assertEqual(score, self.assert_solution(board.T, minimum, limit)[0])

    def test_refinement_locks_crossing_slices_and_converges(self):
        board = np.array([
            [0, 1, 0, 1, 1, 0, 1],
            [0, 1, 1, 1, 0, 1, 1],
            [0, 0, 0, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0, 1, 1],
        ])
        initial = partition(board, 2, 4)
        self.assertEqual(initial[0], 16)
        improved = refine_pairs(board, 2, 4, *initial, 2)
        self.assertEqual(improved[0], 20)
        self.assertEqual(refine_pairs(board, 2, 4, *initial, 100), improved)
        self.assertEqual(self.assert_solution(board, 2, 4, refine=100)[0], improved[0])
        with self.assertRaises(ValueError):
            solve(board, 2, 4, refine=-1)
        with self.assertRaises(ValueError):
            solve(board, 2, 4, fast=True, refine=1)

    def test_wide_rows_do_not_overflow_the_trace(self):
        # Width 65,536 cannot fit into the previous uint16 trace.
        board = np.tile(np.array([[0, 1]], dtype=np.uint8), 32768)
        prefix = np.pad(board.cumsum(1), ((1, 0), (1, 0)))
        scores, widths = strip_scores(prefix, 1, 32768, 65536)
        self.assertEqual(int(scores[0]), 65536)
        self.assertEqual(int(widths[-1, 0]), 65536)

    def test_failed_publication_preserves_previous_solution(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp, "answer")
            out.write_text("previous")
            with patch("app.os.replace", side_effect=OSError("interrupted")), self.assertRaises(OSError):
                construct_output_file([(0, 0, 0, 1)], out)
            self.assertEqual(out.read_text(), "previous")
            self.assertEqual(list(out.parent.iterdir()), [out])

    def test_cli_will_not_overwrite_its_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "input")
            data = "1 2 1 4\nTM\n"
            path.write_text(data)
            args = ["app.py", str(path), "-o", str(path)]
            with patch("sys.argv", args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                AmazingPizza()
            self.assertEqual(exc.exception.code, 2)
            self.assertEqual(path.read_text(), data)

    def test_invalid_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "broken")
            for invalid in ("TX", "M", "TT\nMT"):
                path.write_text("1 2 1 4\n" + invalid)
                with self.assertRaises(ValueError):
                    read_input_file(path)


if __name__ == "__main__":
    unittest.main()
