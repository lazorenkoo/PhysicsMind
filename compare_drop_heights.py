import argparse

import torch

from compare_combined import compare_groups
from compare_refined import check_previous, previous_levels
from diagonal_training import training_groups
from drop_directions import drop_groups
from drop_training import DROPS
from paired_benchmark import paired_counts, report
from policy import load_rough_policy
from train_edits import flatten


LABELS = ("Lowered", "Drops")


def intermediate_drops():
    return tuple(height for height in range(min(DROPS), max(DROPS))
                 if height not in DROPS)


def compare_drop_heights(reference, candidate, start, count, drops=DROPS):
    if not drops or any(drop <= 0 for drop in drops):
        raise ValueError("Expected positive drop heights")
    if len(set(drops)) != len(drops):
        raise ValueError("Expected distinct drop heights")
    vertical = [0] * 4
    diagonal = [0] * 4
    stride = count + count // 6
    for i, drop in enumerate(drops):
        groups = drop_groups(start + i * stride, count, drop)
        straight = paired_counts(reference, candidate, groups[0])
        shifted = paired_counts(reference, candidate,
                                flatten({dx: levels for dx, levels in groups.items() if dx}))
        report(f"Vertical {drop}", straight, *LABELS)
        report(f"Shifted {drop}", shifted, *LABELS)
        for j in range(4):
            vertical[j] += straight[j]
            diagonal[j] += shifted[j]
    report("Vertical", vertical, *LABELS)
    report("Shifted", diagonal, *LABELS)
    total = [a + b for a, b in zip(vertical, diagonal, strict=True)]
    report("All drops", total, *LABELS)
    return vertical, diagonal


def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--intermediate", action="store_true",
                        help="Check all integer drops between training heights")
    options = parser.parse_args(args)
    torch.set_num_threads(2)
    reference = load_rough_policy("rough_lowered.pt", "varied_policy.pt")
    candidate = load_rough_policy("rough_drops.pt", "varied_policy.pt")
    if options.intermediate:
        compare_drop_heights(reference, candidate, 12300000, 300, intermediate_drops())
        return
    compare_drop_heights(reference, candidate, 11900000, 1200)
    groups = training_groups(12000000, 48)
    compare_groups(reference, candidate, groups, LABELS)
    report("Diagonal", paired_counts(reference, candidate, groups["diagonal"]), *LABELS)
    checked = check_previous(reference, candidate, previous_levels(12100000, 150))
    print("Identical predictions on previous levels", checked)


if __name__ == "__main__":
    main()
