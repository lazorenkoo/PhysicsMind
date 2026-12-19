import torch

from combo_benchmark import combo_levels, measure_combo
from mechanics_benchmark import benchmark_sets
from paired_benchmark import paired_counts, report
from policy import load_policy
from training_levels import mirror_level


def comparison_sets(seed, count):
    groups = benchmark_sets(seed, count)
    levels = combo_levels(seed + len(groups) * count, count)
    groups["combo"] = [mirror_level(level) if i % 2 else level
                       for i, level in enumerate(levels)]
    return groups


def compare(reference, candidate, groups):
    total = [0] * 4
    for group, levels in groups.items():
        counts = paired_counts(reference, candidate, levels)
        report(group, counts, "Balanced", "Combo")
        total = [a + b for a, b in zip(total, counts)]
    report("Overall", total, "Balanced", "Combo")
    for name, policy in (("Balanced", reference), ("Combo", candidate)):
        print(name, measure_combo(policy, groups["combo"]))


if __name__ == "__main__":
    torch.set_num_threads(2)
    balanced = load_policy("balanced_policy.pt")
    combo = load_policy("combo_policy.pt")
    compare(balanced, combo, comparison_sets(3300000, 500))
