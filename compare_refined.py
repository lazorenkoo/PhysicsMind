import torch

from combo_benchmark import measure_combo
from mechanics import mechanism_level
from paired_benchmark import paired_counts, report
from policy import load_rough_policy
from training_levels import mirror_level


def rough_levels(start, count):
    if count < 1:
        raise ValueError("Expected at least one level")
    levels = []
    for i in range(count):
        level = mechanism_level(start + i, "combo", "rough")
        levels.append(mirror_level(level) if i % 2 else level)
    return levels


def compare(original, refined, levels):
    counts = paired_counts(original, refined, levels)
    report("Rough slopes", counts, "Original", "Refined")
    for name, policy in (("Original", original), ("Refined", refined)):
        metrics = measure_combo(policy, levels)
        print(name, metrics)
    return counts


if __name__ == "__main__":
    torch.set_num_threads(2)
    original = load_rough_policy("rough_policy.pt", "varied_policy.pt")
    refined = load_rough_policy("rough_refined.pt", "varied_policy.pt")
    compare(original, refined, rough_levels(6300000, 1500))
