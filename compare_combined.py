import torch

from combined_edits import combined_groups
from compare_refined import check_previous, previous_levels
from paired_benchmark import paired_counts, report
from policy import load_rough_policy


def compare_groups(reference, candidate, groups, labels=("Ball", "Combined")):
    results = {}
    for name in ("target", "spring", "ball", "unchanged", "combined"):
        counts = paired_counts(reference, candidate, groups[name])
        results[name] = counts
        report(name, counts, *labels)
    singles = [results[name] for name in ("target", "spring", "ball")]
    results["single"] = [sum(column) for column in zip(*singles, strict=True)]
    report("Single edit", results["single"], *labels)
    return results


def main():
    torch.set_num_threads(2)
    reference = load_rough_policy("rough_ball.pt", "varied_policy.pt")
    candidate = load_rough_policy("rough_combined.pt", "varied_policy.pt")
    groups = combined_groups(8000000, 768)
    compare_groups(reference, candidate, groups)
    checked = check_previous(reference, candidate, previous_levels(8100000, 150))
    print("Identical predictions on previous levels", checked)


if __name__ == "__main__":
    main()
