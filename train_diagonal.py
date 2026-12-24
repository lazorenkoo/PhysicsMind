from pathlib import Path

import torch

from diagonal_training import training_groups
from policy import load_weights
from reinforce_rough import train
from rough_policy import create_rough_policy
from train_edits import flatten, group_hits


def train_diagonal(output):
    if output.exists():
        raise FileExistsError(output)
    original = load_weights(create_rough_policy(), "rough_precision.pt")
    validation = training_groups(10100000, 8)
    print("Precision", group_hits(original, validation))
    training = training_groups(10000000, 24)
    state, step, hits = train(original, flatten(training), flatten(validation),
                              steps=480, lr=0.00007, noise_scale=0.7)
    selected = create_rough_policy()
    selected.load_state_dict(state)
    scores = group_hits(selected.eval(), validation)
    print("Selected", step, scores, hits)
    with output.open("xb") as file:
        torch.save(state, file)
    return step, scores


if __name__ == "__main__":
    torch.set_num_threads(2)
    train_diagonal(Path("rough_diagonal.pt"))
