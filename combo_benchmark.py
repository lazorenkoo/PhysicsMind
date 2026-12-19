from dataclasses import replace

import torch

from mechanics import follows_slope, mechanism_level
from physics import simulate
from policy import load_policy, propose_move


def measure_combo(policy, levels):
    counts = dict(total=0, invalid=0, hits=0, used_both=0, both_hits=0,
                  lost_without_slope=0, lost_without_spring=0, required_both=0)
    for level in levels:
        counts["total"] += 1
        move = propose_move(policy, level)
        if move is None:
            counts["invalid"] += 1
            continue
        slope, spring = level.walls
        result = simulate(level, move, record=True)
        both = result.spring_launches > 0 and follows_slope(result.trajectory, slope)
        counts["used_both"] += both
        if not result.hit:
            continue
        counts["hits"] += 1
        counts["both_hits"] += both
        needs_slope = not simulate(replace(level, walls=(spring,)), move).hit
        needs_spring = not simulate(replace(level, walls=(slope,)), move).hit
        counts["lost_without_slope"] += needs_slope
        counts["lost_without_spring"] += needs_spring
        counts["required_both"] += needs_slope and needs_spring
    return counts


def combo_levels(start, count):
    return [mechanism_level(start + i, "combo") for i in range(count)]


if __name__ == "__main__":
    torch.set_num_threads(2)
    levels = combo_levels(3000000, 200)
    for name in ("shot", "mixed", "validated", "mechanics", "balanced"):
        policy = load_policy(f"{name}_policy.pt")
        print(name, measure_combo(policy, levels))
