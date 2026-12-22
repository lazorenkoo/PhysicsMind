import torch

from compare_refined import rough_levels
from editor import adjust_wall, move_object
from paired_benchmark import paired_counts, report
from policy import load_rough_policy


def apply_edit(level, name, amount):
    if name == "spring":
        x, y = level.walls[1].start
        changed = adjust_wall(level, (x + 30, y), amount)
    elif name in ("target", "ball"):
        x, y = getattr(level, name)
        changed = move_object(level, name, (x, y + amount))
        if changed == level:
            changed = move_object(level, name, (x, y - amount))
    else:
        raise ValueError(f"Unknown edit: {name}")
    if changed == level:
        raise ValueError(f"Cannot change {name} by {amount}")
    return changed


def edited_groups(start, count, distances=(25,), spring_steps=(1,), *, by_change=False):
    groups = {}
    for index, name in enumerate(("target", "spring", "ball")):
        levels = rough_levels(start + index * count, count)
        amounts = spring_steps if name == "spring" else distances
        if not amounts or any(value <= 0 for value in amounts):
            raise ValueError("Expected positive edit sizes")
        edited = []
        for i, level in enumerate(levels):
            direction = 1 if i % 4 < 2 else -1
            amount = amounts[(i // 4) % len(amounts)]
            changed = apply_edit(level, name, direction * amount)
            if by_change:
                if name == "spring":
                    delta = changed.walls[1].spring_height - level.walls[1].spring_height
                else:
                    delta = getattr(changed, name)[1] - getattr(level, name)[1]
                groups.setdefault((name, round(delta, 6)), []).append(changed)
            else:
                edited.append(changed)
        if not by_change:
            groups[name] = edited
    return groups


if __name__ == "__main__":
    torch.set_num_threads(2)
    original = load_rough_policy("rough_policy.pt", "varied_policy.pt", prefer_refined=False)
    refined = load_rough_policy("rough_refined.pt", "varied_policy.pt")
    for group, levels in edited_groups(6500000, 300).items():
        report(group, paired_counts(original, refined, levels), "Original", "Refined")
