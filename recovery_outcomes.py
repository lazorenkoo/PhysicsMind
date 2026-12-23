from collections import Counter

import torch

from combined_edits import combined_groups
from edit_outcomes import shot_outcome
from paired_benchmark import report
from policy import load_rough_policy


def transitions(reference, candidate, levels):
    changes = Counter()
    for level in levels:
        old = shot_outcome(reference, level)
        new = shot_outcome(candidate, level)
        changes[old, new] += 1
    return changes


def summarize(name, changes, labels=("Combined", "Recovery")):
    counts = [0] * 4
    spring = "miss after spring"
    before = after = 0
    for (old, new), number in changes.items():
        counts[2 * (old == "hit") + (new == "hit")] += number
        if old == spring:
            before += number
        if new == spring:
            after += number
    report(name, counts, *labels)
    print("Spring misses", before, after, "recovered", changes[spring, "hit"],
          "lost", changes["hit", spring])
    return counts


if __name__ == "__main__":
    torch.set_num_threads(2)
    original = load_rough_policy("rough_combined.pt", "varied_policy.pt")
    recovery = load_rough_policy("rough_recovery.pt", "varied_policy.pt")
    groups = combined_groups(9000000 - 4 * 1536, 1536)
    single = Counter()
    for name in ("combined", "target", "spring", "ball", "unchanged"):
        changes = transitions(original, recovery, groups[name])
        summarize(name, changes)
        if name in ("target", "spring", "ball"):
            single.update(changes)
    summarize("Single edit", single)
