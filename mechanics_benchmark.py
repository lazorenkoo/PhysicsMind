from dataclasses import replace

import torch

from mechanics import follows_slope, mechanism_level
from physics import simulate
from policy import load_policy, propose_move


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


if __name__ == "__main__":
    torch.set_num_threads(2)
    for surface in ("spring", "soft"):
        levels = [mechanism_level(1100000 + i, surface) for i in range(50)]
        for name in ("shot", "mixed", "validated"):
            policy = load_policy(f"{name}_policy.pt")
            print(surface, name, measure(policy, levels))
