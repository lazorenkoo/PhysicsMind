from collections import Counter

import torch

from combined_edits import combined_groups
from mechanics import follows_slope
from physics import simulate
from policy import load_rough_policy, propose_move


def shot_outcome(policy, level):
    move = propose_move(policy, level)
    if move is None:
        return "invalid"
    result = simulate(level, move, record=True)
    if result.hit:
        return "hit"
    if result.spring_launches:
        return "miss after spring"
    slope = next(wall for wall in level.walls if wall.surface == "rough")
    if follows_slope(result.trajectory, slope):
        return "slope without launch"
    return "no detected roll or launch"


def measure_edits(policy, groups):
    return {name: Counter(shot_outcome(policy, level) for level in levels)
            for name, levels in groups.items()}


if __name__ == "__main__":
    torch.set_num_threads(2)
    model = load_rough_policy("rough_combined.pt", "varied_policy.pt")
    groups = combined_groups(8400000, 384)
    for name, counts in measure_edits(model, groups).items():
        print(name, counts.total(), dict(counts))
