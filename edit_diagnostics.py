import torch

from compare_edits import edited_groups
from policy import load_weights
from rough_policy import create_rough_policy
from train_rough import count_hits


def limit_height(inputs):
    limited = inputs.clone()
    limited[:, 0].clamp_(-1, 1)
    return limited


def height_groups(levels):
    groups = {"low": [], "normal": [], "high": []}
    for level in levels:
        height = level.ball[1]
        name = "low" if height < 450 else "high" if height > 550 else "normal"
        groups[name].append(level)
    return groups


if __name__ == "__main__":
    torch.set_num_threads(2)
    model = load_weights(create_rough_policy(), "rough_refined.pt")
    groups = edited_groups(7200000, 144, (10, 25, 40), (1, 2), by_change=True)
    balls = []
    for (name, delta), levels in sorted(groups.items()):
        print(name, delta, count_hits(model, levels), "/", len(levels))
        if name == "ball":
            balls.extend(levels)
    for name, levels in height_groups(balls).items():
        if levels:
            limited = count_hits(lambda x: model(limit_height(x)), levels)
            print(name, len(levels), "original", count_hits(model, levels), "limited", limited)
