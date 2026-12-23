import torch

from combined_edits import combined_groups
from edit_outcomes import shot_outcome
from paired_benchmark import hit
from policy import load_rough_policy
from train_edits import flatten


def recoverable_misses(current, previous, levels):
    recovered = []
    for level in levels:
        if shot_outcome(current, level) != "miss after spring":
            continue
        if hit(previous, level):
            recovered.append(level)
    return recovered


def spring_training(current, previous, groups):
    training = flatten(groups)
    for name, levels in groups.items():
        recovered = recoverable_misses(current, previous, levels)
        print(name, "recoverable", len(recovered), "/", len(levels))
        training.extend(recovered)
    return training


if __name__ == "__main__":
    torch.set_num_threads(2)
    current = load_rough_policy("rough_combined.pt", "varied_policy.pt")
    previous = load_rough_policy("rough_ball.pt", "varied_policy.pt")
    groups = combined_groups(8500000, 384)
    training = spring_training(current, previous, groups)
    print("Training size", len(training))
