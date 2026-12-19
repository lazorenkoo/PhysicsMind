from dataclasses import replace

import torch

from levels import generate_level
from mechanics import follows_slope, mechanism_level
from physics import simulate
from policy import load_policy, propose_move
from policy_benchmark import ramp_levels
from train_policy import evaluate_policy
from training_levels import mirror_level, training_level


def measure(policy, levels):
    counts = dict(total=0, invalid=0, hits=0, used=0, used_hits=0, lost_without=0)
    for level in levels:
        counts["total"] += 1
        move = propose_move(policy, level)
        if move is None:
            counts["invalid"] += 1
            continue
        result = simulate(level, move, record=True)
        wall, = level.walls
        if wall.surface == "spring":
            used = result.spring_launches > 0
        else:
            used = follows_slope(result.trajectory, wall)
        counts["used"] += used
        if result.hit:
            counts["hits"] += 1
            counts["used_hits"] += used
            if not simulate(replace(level, walls=()), move).hit:
                counts["lost_without"] += 1
    return counts


def benchmark_sets(seed=2200000, count=200):
    hard = []
    for i in range(count):
        level = training_level(seed + count + i, 3)
        hard.append(mirror_level(level) if i % 2 else level)
    sets = {
        "standard": [generate_level(seed + i) for i in range(count)],
        "hard": hard,
        "ramps": ramp_levels(seed + 2 * count, count),
    }
    for offset, surface in enumerate(("spring", "soft"), start=3):
        start = seed + offset * count
        sets[surface] = [mechanism_level(start + i, surface) for i in range(count)]
    return sets


def compare_policies(policies, sets):
    for group, levels in sets.items():
        for name, policy in policies.items():
            if group in ("spring", "soft"):
                counts = measure(policy, levels)
            else:
                counts = dict(total=len(levels), hits=evaluate_policy(policy, levels))
            print(group, name, counts)


if __name__ == "__main__":
    torch.set_num_threads(2)
    names = ("shot", "mixed", "validated", "mechanics")
    policies = {name: load_policy(f"{name}_policy.pt") for name in names}
    compare_policies(policies, benchmark_sets())
