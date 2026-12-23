from compare_edits import apply_edit
from compare_refined import rough_levels
from compare_shifts import horizontal_edit, shift_x
from rough_policy import rough_features
from train_edits import mixed_groups


def combined_edit(level, index):
    changed = horizontal_edit(level, "combined", index)
    if index % 32 >= 16:
        changed = apply_edit(changed, "ball", 25 if index % 128 < 64 else -25)
    if index % 64 >= 32:
        changed = shift_x(changed, "target", 25 if index % 256 < 128 else -25)
    return changed


def combined_groups(start, count):
    groups = mixed_groups(start, count)
    levels = rough_levels(start + 4 * count, 4 * count)
    combined = []
    for i, level in enumerate(levels):
        changed = combined_edit(level, i)
        if rough_features(changed) is None:
            raise ValueError(f"Unsupported combination at index {i}")
        combined.append(changed)
    groups["combined"] = combined
    return groups
