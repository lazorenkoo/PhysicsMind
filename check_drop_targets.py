import torch

from compare_drop_heights import LABELS
from compare_heights import vertical_shifts
from compare_refined import rough_levels
from paired_benchmark import paired_counts, report
from policy import load_rough_policy


def check_targets(reference, candidate, start, count):
    groups = vertical_shifts(start, count, "target")
    targets = [0] * 4
    for distance, levels in sorted(groups.items()):
        counts = paired_counts(reference, candidate, levels)
        report(f"Target {distance:+}", counts, *LABELS)
        for i, value in enumerate(counts):
            targets[i] += value
    report("Target shifts", targets, *LABELS)
    originals = rough_levels(start + count, count)
    unchanged = paired_counts(reference, candidate, originals)
    report("Unchanged", unchanged, *LABELS)
    return targets, unchanged


if __name__ == "__main__":
    torch.set_num_threads(2)
    reference = load_rough_policy("rough_lowered.pt", "varied_policy.pt")
    candidate = load_rough_policy("rough_drops.pt", "varied_policy.pt")
    check_targets(reference, candidate, 12200000, 3600)
