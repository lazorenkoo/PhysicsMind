from collections import defaultdict

import torch

from edit_outcomes import measure_edits
from lowered_ball import lowered_groups
from policy import load_rough_policy


def slope_gap(level):
    slope = next(w for w in level.walls if w.surface == "rough")
    x, y = level.ball
    entry = max(slope.start, slope.end, key=lambda point: point[1])
    return abs(entry[0] - x), y - entry[1]


def gap_groups(levels):
    groups = defaultdict(list)
    for level in levels:
        horizontal, vertical = slope_gap(level)
        height = "low" if vertical < 180 else "high"
        reach = "near" if horizontal < 200 else "far"
        groups[height, reach].append(level)
    return groups


def report_gaps(policy, groups):
    for name, levels in groups.items():
        counts = measure_edits(policy, gap_groups(levels))
        for key, outcomes in sorted(counts.items()):
            print(name, *key, outcomes.total(), dict(outcomes))


if __name__ == "__main__":
    torch.set_num_threads(2)
    model = load_rough_policy("rough_diagonal.pt", "varied_policy.pt")
    groups = lowered_groups(10800000, 2880)
    report_gaps(model, {"down 40": [level for levels in groups.values() for level in levels]})
