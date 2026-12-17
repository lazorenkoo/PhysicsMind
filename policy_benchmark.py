from statistics import pstdev

import torch

from evaluate import fixed_move
from levels import generate_level
from model import choose_move, load_model
from physics import can_place, simulate
from policy import load_policy, propose_move
from training_levels import mirror_level, training_level


def hits(levels, moves):
    return sum(move is not None and can_place(level, move) and simulate(level, move).hit
               for level, move in zip(levels, moves, strict=True))


def compare(name, levels, policy, model=None):
    moves = [propose_move(policy, level) for level in levels]
    angles = [move.angle for move in moves if move is not None]
    fixed = hits(levels, [fixed_move(level) for level in levels])
    spread = pstdev(angles) if angles else 0
    print(name, len(levels), "CNN", hits(levels, moves), "fixed", fixed,
          "invalid", len(levels) - len(angles), "angle SD", round(spread, 3))
    if model is not None:
        print("Classifier", hits(levels, [choose_move(model, level) for level in levels]))


def benchmark(policy, seed=500000, count=50):
    standard = [generate_level(seed + i) for i in range(count)]
    compare("Standard", standard, policy, load_model())
    for stage in range(4):
        levels = [training_level(seed + stage * count + i, stage) for i in range(count)]
        compare(f"Stage {stage}", levels, policy)
        compare(f"Mirror {stage}", [mirror_level(level) for level in levels], policy)


if __name__ == "__main__":
    torch.set_num_threads(2)
    benchmark(load_policy("shot_policy.pt"))
