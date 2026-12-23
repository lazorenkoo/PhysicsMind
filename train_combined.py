from pathlib import Path

import torch

from combined_edits import combined_groups
from policy import load_weights
from reinforce_rough import train
from rough_policy import create_rough_policy
from train_edits import flatten, group_hits


def train_combined(output):
    if output.exists():
        raise FileExistsError(output)
    original = load_weights(create_rough_policy(), "rough_ball.pt")
    training = combined_groups(7800000, 384)
    validation = combined_groups(7900000, 96)
    print("Ball", group_hits(original, validation))
    state, step, hits = train(original, flatten(training), flatten(validation),
                              steps=400, lr=0.0001, noise_scale=0.8)
    selected = create_rough_policy()
    selected.load_state_dict(state)
    scores = group_hits(selected.eval(), validation)
    print("Selected", step, scores, hits)
    with output.open("xb") as file:
        torch.save(state, file)
    return step, scores


if __name__ == "__main__":
    torch.set_num_threads(2)
    train_combined(Path("rough_combined.pt"))
