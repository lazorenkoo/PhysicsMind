from pathlib import Path

import torch

from combined_edits import combined_groups
from policy import load_rough_policy
from reinforce_rough import train
from spring_gaps import spring_gap
from train_edits import flatten, group_hits


def repeat_close(policy, levels):
    training = list(levels)
    for level in levels:
        gap = spring_gap(policy, level)
        if gap is not None and 0 < gap <= 10:
            training.append(level)
    return training


def train_precision(output):
    if output.exists():
        raise FileExistsError(output)
    policy = load_rough_policy("rough_recovery.pt", "varied_policy.pt")
    levels = flatten(combined_groups(9400000, 384))
    training = repeat_close(policy, levels)
    print("Repeated", len(training) - len(levels))
    validation = combined_groups(9500000, 128)
    model = policy.specialist
    print("Recovery", group_hits(model, validation))
    state, step, hits = train(model, training, flatten(validation),
                              steps=400, lr=0.00006, noise_scale=0.6)
    model.load_state_dict(state)
    print("Selected", step, group_hits(model.eval(), validation), hits)
    with output.open("xb") as file:
        torch.save(state, file)


if __name__ == "__main__":
    torch.set_num_threads(2)
    train_precision(Path("rough_precision.pt"))
