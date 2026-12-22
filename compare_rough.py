import torch

from compare_combo import comparison_sets
from compare_varied import surface_groups
from paired_benchmark import hit, report
from policy import load_policy, load_rough_policy
from rough_policy import rough_features


def compare_group(levels, combo, varied, rough):
    counts = {"Combo": [0] * 4, "Varied": [0] * 4}
    selected = 0
    for level in levels:
        selected += rough_features(level) is not None
        candidate = hit(rough, level)
        for name, reference in (("Combo", combo), ("Varied", varied)):
            baseline = hit(reference, level)
            counts[name][2 * baseline + candidate] += 1
    return counts, selected


def main():
    torch.set_num_threads(2)
    combo = load_policy("combo_policy.pt")
    varied = load_policy("varied_policy.pt")
    rough = load_rough_policy("rough_policy.pt", "varied_policy.pt", prefer_refined=False)
    groups = comparison_sets(5500000, 300)
    groups.update(surface_groups(5510000, 500))
    totals = {"Combo": [0] * 4, "Varied": [0] * 4}
    for group, levels in groups.items():
        counts, selected = compare_group(levels, combo, varied, rough)
        print(group, "specialist shots", selected)
        for name, values in counts.items():
            report(group, values, name, "Rough")
            totals[name] = [a + b for a, b in zip(totals[name], values)]
    for name, values in totals.items():
        report("Overall", values, name, "Rough")


if __name__ == "__main__":
    main()
