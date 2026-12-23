from collections import Counter
from math import dist

import torch

from combined_edits import combined_groups
from physics import BALL_RADIUS, simulate
from policy import load_rough_policy, propose_move


def miss_gap(level, trajectory):
    closest = min(dist(point, level.target) for point in trajectory)
    return closest + BALL_RADIUS - level.target_radius


def spring_gap(policy, level):
    move = propose_move(policy, level)
    if move is None:
        return None
    result = simulate(level, move, record=True)
    if result.hit or not result.spring_launches:
        return None
    return miss_gap(level, result.trajectory)


def spring_gaps(policy, levels):
    counts = Counter()
    for level in levels:
        gap = spring_gap(policy, level)
        if gap is None:
            continue
        if gap <= 10:
            counts["within 10"] += 1
        elif gap <= 30:
            counts["10 to 30"] += 1
        else:
            counts["over 30"] += 1
    return counts


if __name__ == "__main__":
    torch.set_num_threads(2)
    model = load_rough_policy("rough_recovery.pt", "varied_policy.pt")
    for name, levels in combined_groups(9300000, 384).items():
        counts = spring_gaps(model, levels)
        print(name, counts.total(), dict(counts))
