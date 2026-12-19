from pathlib import Path

import torch

from policy import load_policy
from train_policy import mechanism_batch
from validate_ramps import select_policy


def main():
    torch.set_num_threads(2)
    output = Path("mechanics_policy.pt")
    validation = mechanism_batch(2100000, 200)
    policy = load_policy("validated_policy.pt")
    step, hits = select_policy(policy, validation, output, mechanisms=True)
    print("Selected step", step, "validation", hits, "/", len(validation))


if __name__ == "__main__":
    main()
