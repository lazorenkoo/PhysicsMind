import torch

from combo_benchmark import measure_combo
from compare_combo import comparison_sets
from mechanics import mechanism_level
from paired_benchmark import paired_counts, report
from policy import load_rough_policy, propose_move
from rough_policy import rough_features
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


def previous_levels(start, count):
    if count < 1:
        raise ValueError("Expected at least one level per group")
    groups = comparison_sets(start, count)
    for material in ("soft", "ice"):
        seed = start + len(groups) * count
        levels = []
        for i in range(count):
            level = mechanism_level(seed + i, "combo", material)
            levels.append(mirror_level(level) if i % 2 else level)
        groups["varied " + material] = levels
    return groups


def check_previous(original, refined, groups):
    checked = 0
    for name, levels in groups.items():
        for index, level in enumerate(levels):
            if rough_features(level) is not None:
                raise ValueError(f"Unexpected rough level in {name} at {index}")
            before = propose_move(original, level, explain=True)
            after = propose_move(refined, level, explain=True)
            if before != after:
                raise AssertionError(f"Changed shot in {name} at {index}: {before} -> {after}")
            checked += 1
        print(name, len(levels), "unchanged shots")
    return checked


if __name__ == "__main__":
    torch.set_num_threads(2)
    original = load_rough_policy("rough_policy.pt", "varied_policy.pt", prefer_refined=False)
    refined = load_rough_policy("rough_refined.pt", "varied_policy.pt")
    compare(original, refined, rough_levels(6300000, 1500))
    check_previous(original, refined, previous_levels(6400000, 300))
