from collections import Counter
from math import isclose

import torch

from compare_edits import apply_edit
from compare_refined import rough_levels
from policy import load_rough_policy
from recovery_outcomes import summarize, transitions


def raised_targets(levels):
    groups = {}
    for level in levels:
        changed = apply_edit(level, "target", 25)
        if not isclose(changed.target[1] - level.target[1], 25):
            continue
        spring = next(w for w in level.walls if w.surface == "spring")
        groups.setdefault(spring.spring_height, []).append(changed)
    return groups


def compare_springs(reference, candidate, levels):
    total = Counter()
    for height, group in sorted(raised_targets(levels).items()):
        changes = transitions(reference, candidate, group)
        summarize(f"Spring {height}", changes)
        total.update(changes)
    print("Excluded", len(levels) - total.total())
    return summarize("Target +25", total)


if __name__ == "__main__":
    torch.set_num_threads(2)
    original = load_rough_policy("rough_combined.pt", "varied_policy.pt")
    recovery = load_rough_policy("rough_recovery.pt", "varied_policy.pt")
    compare_springs(original, recovery, rough_levels(9100000, 3600))
