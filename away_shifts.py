import torch

from compare_diagonal import compare_offsets
from lowered_ball import lowered_groups
from policy import load_rough_policy


AWAY = (-40, -36, -30, -25, -21, -15, -10)


def away_groups(start, blocks):
    if blocks < 1:
        raise ValueError("Expected at least one block")
    count = blocks * 2 * len(AWAY)
    groups = {}
    for i, drop in enumerate(AWAY):
        levels = lowered_groups(start + i * count, count, AWAY, -drop)
        for distance, scenes in levels.items():
            if distance < 0:
                groups[distance, drop] = scenes
    return groups


if __name__ == "__main__":
    torch.set_num_threads(2)
    original = load_rough_policy("rough_precision.pt", "varied_policy.pt")
    diagonal = load_rough_policy("rough_diagonal.pt", "varied_policy.pt")
    compare_offsets(original, diagonal, away_groups(10700000, 60))
