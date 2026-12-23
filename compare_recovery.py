import torch

from combined_edits import combined_groups
from compare_combined import compare_groups
from compare_refined import check_previous, previous_levels
from paired_benchmark import report
from policy import load_rough_policy


def compare_recovery(reference, candidate, groups):
    labels = ("Combined", "Recovery")
    results = compare_groups(reference, candidate, groups, labels)
    edited = [a + b for a, b in zip(results["single"], results["combined"], strict=True)]
    report("All edits", edited, *labels)
    total = [a + b for a, b in zip(edited, results["unchanged"], strict=True)]
    report("Overall", total, *labels)
    return edited, total


def main():
    torch.set_num_threads(2)
    reference = load_rough_policy("rough_combined.pt", "varied_policy.pt")
    candidate = load_rough_policy("rough_recovery.pt", "varied_policy.pt")
    groups = combined_groups(8700000, 768)
    compare_recovery(reference, candidate, groups)
    checked = check_previous(reference, candidate, previous_levels(8800000, 150))
    print("Identical predictions on previous levels", checked)


if __name__ == "__main__":
    main()
