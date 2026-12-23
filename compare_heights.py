import torch

from compare_edits import apply_edit
from compare_refined import rough_levels
from paired_benchmark import paired_counts, report
from policy import load_rough_policy


def vertical_shifts(start, count, name):
    if count < 12 or count % 12:
        raise ValueError("Expected complete groups of 12 levels")
    groups = {}
    for i, level in enumerate(rough_levels(start, count)):
        distance = (10, 25, 40)[(i // 4) % 3]
        delta = distance if i % 4 < 2 else -distance
        changed = apply_edit(level, name, delta)
        actual = round(getattr(changed, name)[1] - getattr(level, name)[1], 6)
        groups.setdefault(actual, []).append(changed)
    return groups


def ball_shifts(start, count):
    return vertical_shifts(start, count, "ball")


def compare_heights(reference, candidate, groups):
    total = [0] * 4
    for delta, levels in sorted(groups.items()):
        counts = paired_counts(reference, candidate, levels)
        report(f"Height {delta:+}", counts, "Ball", "Combined")
        total = [a + b for a, b in zip(total, counts, strict=True)]
    report("All heights", total, "Ball", "Combined")
    return total


if __name__ == "__main__":
    torch.set_num_threads(2)
    original = load_rough_policy("rough_ball.pt", "varied_policy.pt")
    combined = load_rough_policy("rough_combined.pt", "varied_policy.pt")
    compare_heights(original, combined, ball_shifts(8200000, 3600))
