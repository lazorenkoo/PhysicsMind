import torch

from compare_combo import comparison_sets
from paired_benchmark import paired_counts, report
from policy import load_policy
from varied_benchmark import SURFACES, varied_sets


def surface_groups(seed, count):
    pairs = varied_sets(seed, count)
    groups = {}
    for material in SURFACES:
        right = pairs[material + " right"]
        left = pairs[material + " left"]
        groups["varied " + material] = [
            left[i] if i % 2 else right[i] for i in range(count)]
    return groups


def compare(reference, candidate, groups, title):
    total = [0] * 4
    for name, levels in groups.items():
        counts = paired_counts(reference, candidate, levels)
        report(name, counts, "Combo", "Varied")
        total = [a + b for a, b in zip(total, counts)]
    report(title, total, "Combo", "Varied")
    return total


if __name__ == "__main__":
    torch.set_num_threads(2)
    combo = load_policy("combo_policy.pt")
    varied = load_policy("varied_policy.pt")
    old = compare(combo, varied, comparison_sets(4300000, 500), "Previous")
    new = compare(combo, varied, surface_groups(4310000, 500), "New slopes")
    report("Overall", [a + b for a, b in zip(old, new)], "Combo", "Varied")
