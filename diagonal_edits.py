from itertools import product

import torch

from compare_edits import apply_edit
from compare_refined import rough_levels
from compare_shifts import shift_x
from paired_benchmark import hit
from policy import load_rough_policy


DISTANCES = (-40, -25, -10, 10, 25, 40)
OFFSETS = tuple(product(DISTANCES, repeat=2))


def diagonal_groups(start, count, offsets=OFFSETS):
    if not offsets or any(dx == 0 or dy == 0 for dx, dy in offsets):
        raise ValueError("Expected diagonal offsets")
    block = 2 * len(offsets)
    if count < 1 or count % block:
        raise ValueError(f"Expected complete blocks of {block} levels")
    groups = {}
    for i, level in enumerate(rough_levels(start, count)):
        dx, dy = offsets[(i // 2) % len(offsets)]
        moved = shift_x(level, "ball", dx)
        changed = apply_edit(moved, "ball", dy)
        x, y = level.ball
        actual = changed.ball[0] - x, changed.ball[1] - y
        groups.setdefault(actual, []).append(changed)
    return groups


if __name__ == "__main__":
    torch.set_num_threads(2)
    model = load_rough_policy("rough_precision.pt", "varied_policy.pt")
    total = 0
    for offset, levels in sorted(diagonal_groups(9900000, 2880).items()):
        hits = sum(hit(model, level) for level in levels)
        print(*offset, hits, len(levels))
        total += hits
    print("Total", total, "/", 2880)
