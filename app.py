"""Cut a Hash Code pizza into disjoint rectangles using strip and row-pair DP."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def read_input_file(filename):
    with open(filename, encoding="ascii") as source:
        height, width, minimum, limit = map(int, source.readline().split())
        if min(height, width, minimum, limit) < 1:
            raise ValueError("Dimensions and constraints must be positive")
        pizza = np.empty((height, width), dtype=np.uint8)
        for row in range(height):
            ingredients = source.readline().strip()
            if len(ingredients) != width or set(ingredients) - {"M", "T"}:
                raise ValueError(f"Invalid pizza row {row + 1}")
            pizza[row] = [cell == "T" for cell in ingredients]
        if source.read().strip():
            raise ValueError("Unexpected rows after pizza")
    return pizza, height, width, minimum, limit


def strip_scores(prefix, height, minimum, limit, *, starts=None, trace=True):
    """Solve every requested strip of this height from left to right."""
    # Column-major storage keeps all strip starts contiguous. During the
    # scoring pass we need only the last max_width + 1 columns, not a trace.
    if starts is None:
        tomatoes = (prefix[height:] - prefix[:-height]).T.copy()
    else:
        indices = np.asarray(starts)
        tomatoes = (prefix[indices + height] - prefix[indices]).T.copy()
    max_width = min(len(tomatoes) - 1, limit // height)
    ring = max_width + 1
    scores = np.zeros((ring, tomatoes.shape[1]), dtype=np.int32)
    choices = np.zeros_like(tomatoes, dtype=np.min_scalar_type(max_width)) if trace else None
    min_width = (2 * minimum + height - 1) // height
    for end in range(1, len(tomatoes)):
        best = scores[end % ring]
        best[:] = scores[(end - 1) % ring]
        for width in range(min_width, min(end, max_width) + 1):
            area = width * height
            count = tomatoes[end] - tomatoes[end - width]
            candidate = scores[(end - width) % ring] + area
            better = (candidate > best) & (count >= minimum) & (area - count >= minimum)
            np.copyto(best, candidate, where=better)
            if trace:
                np.copyto(choices[end], width, where=better)
    return scores[(len(tomatoes) - 1) % ring].copy(), choices


def can_mix(rows, cols, minimum, limit):
    width = min(cols, limit)
    # Adjacent pair decisions use two byte-sized width records per gap,
    # plus an aligned decision and a ring of scores. Bound this extra memory.
    storage = (rows - 1) * ((cols + 1) * (2 * width + 4) + 8 * (width + 1) ** 2)
    return 2 * minimum <= width <= 255 and storage <= 40 * 1024**2


def pair_scores(row_prefix, minimum, limit, starts=None):
    """Solve adjacent row pairs, allowing one- and two-row slices to mix."""
    if starts is None:
        starts = np.arange(len(row_prefix) - 1)
    starts = np.asarray(starts)
    pair_count, cols = len(starts), row_prefix.shape[1] - 1
    row_counts = np.empty((2, cols + 1, pair_count), dtype=row_prefix.dtype)
    row_counts[0] = row_prefix[starts].T
    row_counts[1] = row_prefix[starts + 1].T
    width_limit = min(limit, cols)
    ring = width_limit + 1
    # F(i, j) is the best score for i cells in the first row and j in
    # the second. The longer row ends with either a gap or a single-row
    # slice. A double-row slice can end only when both rows are aligned.
    # Removing a slice from the longer prefix keeps |i-j| <= width_limit.
    # Store only this band, mirrored for each choice of leading row.
    scores = np.zeros((2, ring, ring, pair_count), dtype=np.int32)
    choices = np.zeros((cols + 1, 2, width_limit, pair_count), dtype=np.uint8)
    aligned = np.zeros((cols + 1, pair_count), dtype=np.int32)
    for end in range(1, cols + 1):
        pos = end % ring
        trailing = np.arange(end - 1, max(-1, end - ring), -1) % ring
        best = scores[:, (end - 1) % ring, trailing]
        single = {}
        for width in range(2 * minimum, min(end, width_limit) + 1):
            count = row_counts[:, end] - row_counts[:, end - width]
            valid = (count >= minimum) & (width - count >= minimum)
            single[width] = valid[0]
            candidate = scores[:, (end - width) % ring, trailing] + width
            better = (candidate > best) & valid[:, None, :]
            np.copyto(best, candidate, where=better)
            np.copyto(choices[end, :, :len(trailing)], width, where=better)

        scores[:, pos, trailing] = best
        scores[:, trailing, pos] = best[::-1]
        # With equal lengths, peel the last cell of the first row.
        both = best[1, 0].copy()
        for width, valid in single.items():
            candidate = best[1, width - 1] + width
            better = (candidate > both) & valid
            np.copyto(both, candidate, where=better)
            np.copyto(aligned[end], width, where=better)
        for width in range(minimum, min(end, limit // 2) + 1):
            count = row_counts[:, end] - row_counts[:, end - width]
            total = count[0] + count[1]
            prev = (end - width) % ring
            candidate = scores[0, prev, prev] + 2 * width
            better = (candidate > both) & (total >= minimum) & (2 * width - total >= minimum)
            np.copyto(both, candidate, where=better)
            np.copyto(aligned[end], -width, where=better)
        scores[:, pos, pos] = both

    return scores[0, cols % ring, cols % ring].copy(), (choices, aligned)


def pair_slices(cuts, start, index=None):
    """Trace one pair. Positive widths are single-row cuts, negative ones span both."""
    if index is None:
        index = start
    choices, aligned = cuts
    ends = [len(aligned) - 1] * 2
    while max(ends):
        lead = int(ends[1] > ends[0])
        end = ends[lead]
        gap = end - ends[1 - lead]
        if gap:
            width = int(choices[end, lead, gap - 1, index])
        else:
            width = int(aligned[end, index])
        if width < 0:
            yield start, end + width, start + 1, end - 1
            ends = [end + width] * 2
        else:
            if width:
                yield start + lead, end - width, start + lead, end - 1
            ends[lead] -= width or 1


def partition(pizza, minimum, limit, *, fast=False):
    rows, cols = pizza.shape
    prefix = np.zeros((rows + 1, cols + 1), dtype=np.int32)
    prefix[1:, 1:] = pizza.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)

    # Only the mixed pair trace is retained. For all other heights,
    # reconstruct the chosen strips in a smaller batch.
    scores = {}
    pair_cuts = None
    for height in range(1, min(rows, limit) + 1):
        if (2 * minimum + height - 1) // height <= min(cols, limit // height):
            if height == 2 and not fast and can_mix(rows, cols, minimum, limit):
                scores[height], pair_cuts = pair_scores(prefix[1:] - prefix[:-1], minimum, limit)
            else:
                scores[height], _ = strip_scores(prefix, height, minimum, limit, trace=False)

    best = [0] * (rows + 1)
    cuts = [0] * (rows + 1)
    for end in range(1, rows + 1):
        best[end] = best[end - 1]
        for height, values in scores.items():
            if height > end:
                break
            candidate = best[end - height] + int(values[end - height])
            if candidate > best[end]:
                best[end], cuts[end] = candidate, height

    strips = {}
    end = rows
    while end:
        height = cuts[end]
        if height:
            strips.setdefault(height, []).append(end - height)
        end -= height or 1
    slices = []
    for height, starts in strips.items():
        if height == 2 and pair_cuts is not None:
            for start in starts:
                slices.extend(pair_slices(pair_cuts, start))
            continue
        _, choices = strip_scores(prefix, height, minimum, limit, starts=starts)
        for index, row in enumerate(starts):
            col = cols
            while col:
                width = int(choices[col, index])
                if width:
                    slices.append((row, col - width, row + height - 1, col - 1))
                col -= width or 1
    return best[-1], slices


def refine_pairs(pizza, minimum, limit, score, slices, rounds):
    """Re-cut alternating pairs, locking all slices that cross their boundaries."""
    rows, cols = pizza.shape
    if not can_mix(rows, cols, minimum, limit):
        return score, slices
    pending = set(range(rows - 1))
    for _ in range(rounds):
        previous = score
        for offset in (0, 1):
            if score == pizza.size:
                break
            groups = {r: [] for r in range(offset, rows - 1, 2) if r in pending}
            if not groups:
                continue
            pending.difference_update(groups)
            locked = []
            grid = pizza.astype(np.int32)
            for top, left, bottom, right in slices:
                anchor = top - (top - offset) % 2
                if anchor in groups and bottom <= anchor + 1:
                    groups[anchor].append((top, left, bottom, right))
                else:
                    locked.append((top, left, bottom, right))
                    # Such a count exceeds the area of any legal rectangle
                    # in these two rows, so no new cut can include this cell.
                    grid[top:bottom + 1, left:right + 1] = 2 * cols + 1
            row_prefix = np.zeros((rows, cols + 1), dtype=np.int64)
            grid.cumsum(1, out=row_prefix[:, 1:])
            scores, cuts = pair_scores(row_prefix, minimum, limit, list(groups))
            for index, (start, old) in enumerate(groups.items()):
                old_score = sum((b - r + 1) * (d - c + 1) for r, c, b, d in old)
                gain = int(scores[index]) - old_score
                if gain > 0:
                    locked.extend(pair_slices(cuts, start, index))
                    score += gain
                    # Only the two neighbouring pair problems have changed.
                    pending.update((start - 1, start + 1))
                else:
                    locked.extend(old)
            slices = locked
        if score == previous:
            break
    return score, slices


def solve(pizza, minimum, limit, *, fast=False, refine=0):
    """Choose the better orientation, then optionally improve adjacent pairs."""
    if refine < 0 or (fast and refine):
        raise ValueError("Refinement must be nonnegative and requires mixed cuts")
    if minimum < 1 or limit < 1:
        raise ValueError("Slice constraints must be positive")
    if limit < 2 * minimum or pizza.size < 2 * minimum:
        return 0, []
    tomatoes = int(pizza.sum())
    if min(tomatoes, pizza.size - tomatoes) < minimum:
        return 0, []
    if pizza.size <= limit:
        return pizza.size, [(0, 0, pizza.shape[0] - 1, pizza.shape[1] - 1)]
    score, slices = partition(pizza, minimum, limit, fast=fast)
    transpose = False
    if score < pizza.size:
        other, rotated = partition(pizza.T, minimum, limit, fast=fast)
        if other > score:
            transpose = True
            score, slices = other, rotated
    if refine and score < pizza.size:
        board = pizza.T if transpose else pizza
        score, slices = refine_pairs(board, minimum, limit, score, slices, refine)
    if transpose:
        slices = [(c, r, d, b) for r, c, b, d in slices]
    return score, sorted(slices)


def construct_output_file(slices, filename="output.in"):
    destination = Path(filename)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="ascii", newline="\n", dir=destination.parent, delete=False
        ) as output:
            temporary = Path(output.name)
            print(len(slices), file=output)
            for coords in slices:
                print(*coords, file=output)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def AmazingPizza():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=Path("files/input/small.in"))
    parser.add_argument("-o", "--output", type=Path, default=Path("output.in"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fast", action="store_true", help="Use only single-height strip cuts")
    modes.add_argument(
        "--refine", type=int, default=0, metavar="ROUNDS",
        help="Alternate row pairings up to ROUNDS times or until convergence",
    )
    args = parser.parse_args()
    if args.refine < 0:
        parser.error("--refine must be nonnegative")
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose an output file different from the input")
    pizza, height, width, minimum, limit = read_input_file(args.input)
    score, slices = solve(pizza, minimum, limit, fast=args.fast, refine=args.refine)
    construct_output_file(slices, args.output)
    print(f"{score}/{height * width} cells covered in {len(slices)} slices")


if __name__ == "__main__":
    AmazingPizza()
