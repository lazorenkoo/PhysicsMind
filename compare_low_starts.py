from collections import Counter

import torch

from compare_combined import compare_groups
from compare_refined import check_previous, previous_levels
from diagonal_training import training_groups
from lowered_ball import lowered_groups
from paired_benchmark import paired_counts, report
from policy import load_rough_policy
from recovery_outcomes import summarize, transitions
from slope_gaps import gap_groups
from train_edits import flatten


LABELS = ("Diagonal", "Lowered")


def compare_low_starts(reference, candidate, levels):
    total = Counter()
    for (height, reach), scenes in sorted(gap_groups(levels).items()):
        changes = transitions(reference, candidate, scenes)
        summarize(f"{height} {reach}", changes, LABELS)
        total.update(changes)
    return summarize("Low starts", total, LABELS)


def main():
    torch.set_num_threads(2)
    reference = load_rough_policy("rough_diagonal.pt", "varied_policy.pt")
    candidate = load_rough_policy("rough_lowered.pt", "varied_policy.pt")
    levels = flatten(lowered_groups(11100000, 5760))
    compare_low_starts(reference, candidate, levels)
    groups = training_groups(11200000, 48)
    compare_groups(reference, candidate, groups, LABELS)
    counts = paired_counts(reference, candidate, groups["diagonal"])
    report("Diagonal shifts", counts, *LABELS)
    checked = check_previous(reference, candidate, previous_levels(11300000, 150))
    print("Identical predictions on previous levels", checked)


if __name__ == "__main__":
    main()
