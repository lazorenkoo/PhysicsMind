from collections import Counter

import torch

from combined_edits import combined_groups
from compare_refined import check_previous, previous_levels
from policy import load_rough_policy
from recovery_outcomes import summarize, transitions


def compare_precision(reference, candidate, groups):
    labels = ("Recovery", "Precision")
    single = Counter()
    for name in ("target", "spring", "ball"):
        changes = transitions(reference, candidate, groups[name])
        summarize(name, changes, labels)
        single.update(changes)
    summarize("Single edit", single, labels)
    combined = transitions(reference, candidate, groups["combined"])
    summarize("Combined edits", combined, labels)
    edited = single + combined
    summarize("All edits", edited, labels)
    unchanged = transitions(reference, candidate, groups["unchanged"])
    summarize("Unchanged", unchanged, labels)
    return summarize("Overall", edited + unchanged, labels)


def main():
    torch.set_num_threads(2)
    reference = load_rough_policy("rough_recovery.pt", "varied_policy.pt")
    candidate = load_rough_policy("rough_precision.pt", "varied_policy.pt")
    compare_precision(reference, candidate, combined_groups(9600000, 1536))
    checked = check_previous(reference, candidate, previous_levels(9700000, 150))
    print("Identical predictions on previous levels", checked)


if __name__ == "__main__":
    main()
