from pathlib import Path

import torch

from lowered_training import low_training_groups
from train_diagonal import train_shifts


def train_lowered(output):
    return train_shifts(output, "rough_diagonal.pt", "Diagonal", low_training_groups,
                        (10900000, 12), (11000000, 4))


if __name__ == "__main__":
    torch.set_num_threads(2)
    train_lowered(Path("rough_lowered.pt"))
