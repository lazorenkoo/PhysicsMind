from pathlib import Path

import torch

from combo_benchmark import combo_levels
from mechanics_benchmark import benchmark_sets
from policy import load_policy
from validate_ramps import select_policy


def main():
    torch.set_num_threads(2)
    output = Path("combo_policy.pt")
    validation = combo_levels(3200000, 150)
    for levels in benchmark_sets(3210000, 50).values():
        validation.extend(levels)
    policy = load_policy("balanced_policy.pt")
    step, hits = select_policy(policy, validation, output, combo=True)
    print("Selected step", step, "validation", hits, "/", len(validation))


if __name__ == "__main__":
    main()
