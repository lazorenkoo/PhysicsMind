from collections import Counter

import torch

from compare_edits import apply_edit
from compare_low_starts import LABELS
from compare_refined import rough_levels
from lowered_ball import lowered_groups
from policy import load_rough_policy
from recovery_outcomes import summarize, transitions


def drop_groups(start, count, drop):
    groups = lowered_groups(start, count, drop=drop)
    vertical = []
    for level in rough_levels(start + count, count // 6):
        moved = apply_edit(level, "ball", -drop)
        if moved.ball[1] == level.ball[1] - drop:
            vertical.append(moved)
    groups[0] = vertical
    return groups


def compare_directions(reference, candidate, groups, labels=LABELS):
    diagonal = Counter()
    for distance, levels in sorted(groups.items()):
        changes = transitions(reference, candidate, levels)
        summarize(f"Toward target {distance:+}", changes, labels)
        if distance:
            diagonal.update(changes)
    return summarize("Diagonal only", diagonal, labels)


if __name__ == "__main__":
    torch.set_num_threads(2)
    original = load_rough_policy("rough_diagonal.pt", "varied_policy.pt")
    candidate = load_rough_policy("rough_lowered.pt", "varied_policy.pt")
    compare_directions(original, candidate, drop_groups(11600000, 4800, 45))
