import torch

from compare_refined import check_previous, previous_levels
from paired_benchmark import paired_counts, report
from policy import load_rough_policy
from train_edits import mixed_groups


def compare_edits(reference, candidate, groups):
    edited = [0] * 4
    for name in ("target", "spring", "ball"):
        counts = paired_counts(reference, candidate, groups[name])
        report(name, counts, "Refined", "Ball")
        edited = [a + b for a, b in zip(edited, counts, strict=True)]
    report("Edited", edited, "Refined", "Ball")
    unchanged = paired_counts(reference, candidate, groups["unchanged"])
    report("Unchanged", unchanged, "Refined", "Ball")
    total = [a + b for a, b in zip(edited, unchanged, strict=True)]
    report("Overall", total, "Refined", "Ball")
    return edited, unchanged


def main():
    torch.set_num_threads(2)
    reference = load_rough_policy("rough_refined.pt", "varied_policy.pt")
    candidate = load_rough_policy("rough_ball.pt", "varied_policy.pt")
    groups = mixed_groups(7300000, 960)
    compare_edits(reference, candidate, groups)
    checked = check_previous(reference, candidate, previous_levels(7400000, 150))
    print("Identical predictions on previous levels", checked)


if __name__ == "__main__":
    main()
