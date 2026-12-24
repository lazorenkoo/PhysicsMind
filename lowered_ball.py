from collections import Counter

import torch

from compare_diagonal import LABELS
from compare_edits import apply_edit
from compare_refined import rough_levels
from compare_shifts import shift_x
from diagonal_edits import DISTANCES
from policy import load_rough_policy
from recovery_outcomes import summarize, transitions


def lowered_groups(start, count, distances=DISTANCES, drop=40):
    if not distances or drop <= 0 or 0 in distances:
        raise ValueError("Expected horizontal shifts and a positive drop")
    block = 2 * len(distances)
    if count < 1 or count % block:
        raise ValueError(f"Expected complete blocks of {block} levels")
    groups = {}
    for i, level in enumerate(rough_levels(start, count)):
        x, y = level.ball
        direction = 1 if level.target[0] > x else -1
        distance = distances[(i // 2) % len(distances)]
        shifted = shift_x(level, "ball", direction * distance)
        changed = apply_edit(shifted, "ball", -drop)
        if changed.ball[1] != y - drop:
            continue
        actual = direction * (changed.ball[0] - x)
        groups.setdefault(actual, []).append(changed)
    return groups


def compare_lowered(reference, candidate, groups):
    total = Counter()
    for distance, levels in sorted(groups.items()):
        changes = transitions(reference, candidate, levels)
        summarize(f"Toward target {distance:+}", changes, LABELS)
        total.update(changes)
    summarize("Lowered", total, LABELS)
    for result in sorted({value for pair in total for value in pair}):
        before = sum(n for (old, new), n in total.items() if old == result)
        after = sum(n for (old, new), n in total.items() if new == result)
        print(result, before, after)


if __name__ == "__main__":
    torch.set_num_threads(2)
    original = load_rough_policy("rough_precision.pt", "varied_policy.pt")
    diagonal = load_rough_policy("rough_diagonal.pt", "varied_policy.pt")
    compare_lowered(original, diagonal, lowered_groups(10500000, 3600))
