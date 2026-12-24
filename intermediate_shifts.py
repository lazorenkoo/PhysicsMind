from itertools import product

import torch

from compare_diagonal import compare_offsets
from diagonal_edits import diagonal_groups
from policy import load_rough_policy


INTERMEDIATE = (-36, -30, -21, -15, 15, 21, 30, 36)
OFFSETS = tuple(product(INTERMEDIATE, repeat=2))


def intermediate_groups(start, blocks):
    count = blocks * 2 * len(OFFSETS)
    return diagonal_groups(start, count, offsets=OFFSETS)


if __name__ == "__main__":
    torch.set_num_threads(2)
    original = load_rough_policy("rough_precision.pt", "varied_policy.pt")
    diagonal = load_rough_policy("rough_diagonal.pt", "varied_policy.pt")
    compare_offsets(original, diagonal, intermediate_groups(10600000, 40))
