import torch

from compare_shifts import horizontal_edit
from mechanics import mechanism_example
from paired_benchmark import paired_counts, report
from physics import WIDTH, Platform, can_place, simulate
from policy import load_rough_policy
from training_levels import mirror_level


def confirmed_levels(start, count, name):
    if count < 1:
        raise ValueError("Expected at least one level")
    levels = []
    for i in range(count):
        level, move = mechanism_example(start + i, "combo", "rough")
        if i % 2:
            level = mirror_level(level)
            move = Platform(WIDTH - move.x, move.y, -move.angle)
        changed = horizontal_edit(level, name, i)
        if can_place(changed, move) and simulate(changed, move).hit:
            levels.append(changed)
    return levels


if __name__ == "__main__":
    torch.set_num_threads(2)
    reference = load_rough_policy("rough_refined.pt", "varied_policy.pt")
    candidate = load_rough_policy("rough_ball.pt", "varied_policy.pt")
    for index, name in enumerate(("ball", "target", "combined")):
        levels = confirmed_levels(7600000 + index * 480, 480, name)
        report(name, paired_counts(reference, candidate, levels), "Refined", "Ball")
