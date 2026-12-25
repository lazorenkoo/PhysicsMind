from pathlib import Path

import torch

from drop_training import varied_drop_groups
from train_diagonal import train_shifts


def train_drops(output):
    return train_shifts(output, "rough_lowered.pt", "Lowered", varied_drop_groups,
                        (11700000, 12), (11800000, 4))


if __name__ == "__main__":
    torch.set_num_threads(2)
    train_drops(Path("rough_drops.pt"))
