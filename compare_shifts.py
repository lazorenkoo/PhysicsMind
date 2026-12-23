import torch

from compare_edits import apply_edit
from compare_refined import rough_levels
from editor import move_object
from paired_benchmark import paired_counts, report
from policy import load_rough_policy


def shift_x(level, name, distance):
    if name not in ("ball", "target"):
        raise ValueError("Expected ball or target")
    x, y = getattr(level, name)
    for dx in (distance, -distance):
        changed = move_object(level, name, (x + dx, y))
        if changed != level:
            return changed
    raise ValueError("Horizontal shift outside level")


def horizontal_edit(level, name, i):
    direction = 1 if i % 4 < 2 else -1
    distance = (10, 25, 40)[(i // 4) % 3]
    if name == "combined":
        changed = shift_x(level, "ball", direction * distance)
        changed = apply_edit(changed, "target", 25 if i % 8 < 4 else -25)
        changed = apply_edit(changed, "spring", 1 if i % 16 < 8 else -1)
    else:
        changed = shift_x(level, name, direction * distance)
    return changed


def shifted_groups(start, count):
    groups = {}
    for index, name in enumerate(("ball", "target", "combined")):
        levels = rough_levels(start + index * count, count)
        edited = []
        for i, level in enumerate(levels):
            edited.append(horizontal_edit(level, name, i))
        groups[name] = edited
    return groups


if __name__ == "__main__":
    torch.set_num_threads(2)
    reference = load_rough_policy("rough_refined.pt", "varied_policy.pt")
    candidate = load_rough_policy("rough_ball.pt", "varied_policy.pt")
    for group, levels in shifted_groups(7500000, 480).items():
        report(group, paired_counts(reference, candidate, levels), "Refined", "Ball")
