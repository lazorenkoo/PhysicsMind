import torch

from combined_edits import combined_groups
from compare_combined import compare_groups
from compare_refined import check_previous, previous_levels
from diagonal_edits import diagonal_groups
from paired_benchmark import paired_counts, report
from policy import load_rough_policy


LABELS = ("Precision", "Diagonal")


def compare_offsets(reference, candidate, groups):
    by_x = {}
    by_y = {}
    total = [0] * 4
    for (dx, dy), levels in sorted(groups.items()):
        counts = paired_counts(reference, candidate, levels)
        horizontal = by_x.setdefault(dx, [0] * 4)
        vertical = by_y.setdefault(dy, [0] * 4)
        for i, count in enumerate(counts):
            horizontal[i] += count
            vertical[i] += count
            total[i] += count
    for axis, results in (("dx", by_x), ("dy", by_y)):
        for distance, counts in sorted(results.items()):
            report(f"{axis} {distance:+}", counts, *LABELS)
    report("All diagonals", total, *LABELS)
    return by_x, by_y, total


def main():
    torch.set_num_threads(2)
    reference = load_rough_policy("rough_precision.pt", "varied_policy.pt")
    candidate = load_rough_policy("rough_diagonal.pt", "varied_policy.pt")
    compare_offsets(reference, candidate, diagonal_groups(10200000, 5760))
    compare_groups(reference, candidate, combined_groups(10300000, 768), LABELS)
    checked = check_previous(reference, candidate, previous_levels(10400000, 150))
    print("Identical predictions on previous levels", checked)


if __name__ == "__main__":
    main()
