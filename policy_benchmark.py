from statistics import pstdev

import torch

from evaluate import fixed_move
from levels import generate_level
from model import choose_move, load_model
from physics import can_place, simulate
from policy import decode_shot, load_policy, observations, propose_move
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


def ramp_levels(seed=700000, count=200):
    levels = []
    for i in range(count):
        level = training_level(seed + i, i % 4, ramp=True)
        levels.append(mirror_level(level) if (i // 4) % 2 else level)
    return levels


@torch.inference_mode()
def paired_moves(policy, levels):
    before, after = [], []
    for level in levels:
        action = policy(observations([level]))[0].tolist()
        before.append(decode_shot(level, action, adjust=False)[0])
        after.append(decode_shot(level, action)[0])
    return before, after


def compare_adjustment(policy, levels):
    before, after = paired_moves(policy, levels)
    for name, moves in (("Raw", before), ("Adjusted", after)):
        print(name, "hits", hits(levels, moves), "invalid", moves.count(None), "total", len(levels))
    return before, after


def score_stages(policy, levels, stages=4):
    before, after = paired_moves(policy, levels)
    rows = []
    for stage in range(stages):
        group = levels[stage::stages]
        raw = before[stage::stages]
        adjusted = after[stage::stages]
        rows.append((len(group), hits(group, raw), raw.count(None),
                     hits(group, adjusted), adjusted.count(None)))
    return rows


def compare_policies(seed=810000):
    groups = {
        "ramps": ramp_levels(seed),
        "standard": [generate_level(seed + 10000 + i) for i in range(100)],
        "custom": [training_level(seed + 20000 + i, i % 4) for i in range(200)],
    }
    print("model group stage count raw_hits raw_invalid adjusted_hits adjusted_invalid")
    for name in ("shot", "mixed", "ramp"):
        policy = load_policy(f"{name}_policy.pt")
        for group, levels in groups.items():
            stages = 1 if group == "standard" else 4
            rows = score_stages(policy, levels, stages)
            for stage, row in enumerate(rows):
                print(name, group, stage, *row)
            print(name, group, "all", *map(sum, zip(*rows)))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--seed", type=int, default=810000)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.compare:
        compare_policies(args.seed)
        raise SystemExit
    benchmark(load_policy("shot_policy.pt"))
    ramps = ramp_levels()
    for path in ("shot_policy.pt", "mixed_policy.pt"):
        print(path)
        compare_adjustment(load_policy(path), ramps)
