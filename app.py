"""Cut a Hash Code pizza into disjoint rectangles using two levels of DP."""

import argparse
from pathlib import Path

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


def strip_scores(prefix, height, minimum, limit):
    """Solve every strip of this height at once, from left to right."""
    # Column-major storage keeps the vector of all strip starts contiguous.
    tomatoes = (prefix[height:] - prefix[:-height]).T.copy()
    scores = np.zeros_like(tomatoes)
    choices = np.zeros_like(tomatoes, dtype=np.uint16)
    min_width = (2 * minimum + height - 1) // height
    for end in range(1, len(scores)):
        scores[end] = scores[end - 1]  # Leave this column unused.
        for width in range(min_width, min(end, limit // height) + 1):
            area = width * height
            count = tomatoes[end] - tomatoes[end - width]
            candidate = scores[end - width] + area
            better = (candidate > scores[end]) & (count >= minimum) & (area - count >= minimum)
            scores[end, better] = candidate[better]
            choices[end, better] = width
    return scores[-1], choices


def partition(pizza, minimum, limit):
    rows, cols = pizza.shape
    prefix = np.zeros((rows + 1, cols + 1), dtype=np.int32)
    prefix[1:, 1:] = pizza.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)

    # Store only final scores for all strips. Recompute the cuts for chosen
    # strips in batches during reconstruction to keep memory bounded.
    scores = {}
    for height in range(1, min(rows, limit) + 1):
        if (2 * minimum + height - 1) // height <= min(cols, limit // height):
            scores[height] = strip_scores(prefix, height, minimum, limit)[0].copy()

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
        _, choices = strip_scores(prefix, height, minimum, limit)
        for row in starts:
            col = cols
            while col:
                width = int(choices[col, row])
                if width:
                    slices.append((row, col - width, row + height - 1, col - 1))
                col -= width or 1
    return best[-1], slices


def solve(pizza, minimum, limit):
    """Choose the better of horizontal and vertical partitions."""
    score, slices = partition(pizza, minimum, limit)
    if score < pizza.size:
        other, rotated = partition(pizza.T, minimum, limit)
        if other > score:
            return other, sorted((c, r, d, b) for r, c, b, d in rotated)
    return score, sorted(slices)


def construct_output_file(slices, filename="output.in"):
    with open(filename, "w", encoding="ascii", newline="\n") as output:
        print(len(slices), file=output)
        for coords in slices:
            print(*coords, file=output)


def AmazingPizza():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=Path("files/input/small.in"))
    parser.add_argument("-o", "--output", type=Path, default=Path("output.in"))
    args = parser.parse_args()
    pizza, height, width, minimum, limit = read_input_file(args.input)
    score, slices = solve(pizza, minimum, limit)
    construct_output_file(slices, args.output)
    print(f"{score}/{height * width} cells covered in {len(slices)} slices")


if __name__ == "__main__":
    AmazingPizza()
