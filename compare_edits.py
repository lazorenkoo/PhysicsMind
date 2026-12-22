import torch

from compare_refined import rough_levels
from editor import adjust_wall, move_object
from paired_benchmark import paired_counts, report
from policy import load_rough_policy


def edited_groups(start, count):
    groups = {}
    for index, name in enumerate(("target", "spring", "ball")):
        levels = rough_levels(start + index * count, count)
        edited = []
        for i, level in enumerate(levels):
            direction = 1 if i % 4 < 2 else -1
            if name == "spring":
                spring = level.walls[1]
                x, y = spring.start
                changed = adjust_wall(level, (x + 30, y), direction)
            else:
                x, y = getattr(level, name)
                changed = move_object(level, name, (x, y + 25 * direction))
                if changed == level:
                    changed = move_object(level, name, (x, y - 25 * direction))
            if changed == level:
                raise ValueError(f"Unchanged {name} at index {i}")
            edited.append(changed)
        groups[name] = edited
    return groups


if __name__ == "__main__":
    torch.set_num_threads(2)
    original = load_rough_policy("rough_policy.pt", "varied_policy.pt", prefer_refined=False)
    refined = load_rough_policy("rough_refined.pt", "varied_policy.pt")
    for group, levels in edited_groups(6500000, 300).items():
        report(group, paired_counts(original, refined, levels), "Original", "Refined")
