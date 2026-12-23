import torch

from compare_heights import vertical_shifts
from edit_outcomes import shot_outcome
from paired_benchmark import report
from policy import load_rough_policy


def compare_targets(reference, candidate, groups):
    total = [0] * 4
    misses = [0, 0]
    for delta, levels in sorted(groups.items()):
        counts = [0] * 4
        spring = [0, 0]
        for level in levels:
            old = shot_outcome(reference, level)
            new = shot_outcome(candidate, level)
            counts[2 * (old == "hit") + (new == "hit")] += 1
            spring[0] += old == "miss after spring"
            spring[1] += new == "miss after spring"
        report(f"Target {delta:+}", counts, "Combined", "Recovery")
        print("Misses after spring", *spring)
        total = [a + b for a, b in zip(total, counts, strict=True)]
        misses = [a + b for a, b in zip(misses, spring, strict=True)]
    report("All targets", total, "Combined", "Recovery")
    print("Total misses after spring", *misses)
    return total, misses


if __name__ == "__main__":
    torch.set_num_threads(2)
    original = load_rough_policy("rough_combined.pt", "varied_policy.pt")
    recovery = load_rough_policy("rough_recovery.pt", "varied_policy.pt")
    compare_targets(original, recovery, vertical_shifts(8900000, 3600, "target"))
