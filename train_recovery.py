from pathlib import Path

import torch

from combined_edits import combined_groups
from policy import load_rough_policy
from reinforce_rough import train
from rough_policy import create_rough_policy
from spring_misses import spring_training
from train_edits import flatten, group_hits


def train_recovery(output):
    if output.exists():
        raise FileExistsError(output)
    current = load_rough_policy("rough_combined.pt", "varied_policy.pt")
    previous = load_rough_policy("rough_ball.pt", "varied_policy.pt")
    training = spring_training(current, previous, combined_groups(8500000, 384))
    validation = combined_groups(8600000, 128)
    print("Combined", group_hits(current.specialist, validation))
    state, step, hits = train(current.specialist, training, flatten(validation),
                              steps=400, lr=0.00007, noise_scale=0.7)
    selected = create_rough_policy()
    selected.load_state_dict(state)
    scores = group_hits(selected.eval(), validation)
    print("Selected", step, scores, hits)
    with output.open("xb") as file:
        torch.save(state, file)
    return step, scores


if __name__ == "__main__":
    torch.set_num_threads(2)
    train_recovery(Path("rough_recovery.pt"))
