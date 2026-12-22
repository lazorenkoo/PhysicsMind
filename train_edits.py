import torch

from compare_edits import edited_groups
from compare_refined import rough_levels
from policy import load_weights
from rough_policy import create_rough_policy, rough_features
from train_rough import count_hits


def mixed_groups(start, count):
    if count < 1:
        raise ValueError("Expected levels in each group")
    groups = edited_groups(start, count, distances=(10, 25, 40), spring_steps=(1, 2))
    groups["unchanged"] = rough_levels(start + 3 * count, count)
    for name, levels in groups.items():
        if any(rough_features(level) is None for level in levels):
            raise ValueError(f"Unexpected geometry in {name}")
    return groups


def flatten(groups):
    return [level for levels in groups.values() for level in levels]


def group_hits(model, groups):
    return {name: count_hits(model, levels) for name, levels in groups.items()}


if __name__ == "__main__":
    torch.set_num_threads(2)
    original = load_weights(create_rough_policy(), "rough_refined.pt")
    validation = mixed_groups(7200000, 144)
    scores = group_hits(original, validation)
    print("Refined", scores, sum(scores.values()), "/", len(flatten(validation)))
