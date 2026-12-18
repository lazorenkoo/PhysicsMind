from pathlib import Path

import torch

from policy import load_policy
from train_policy import train_policy


def main():
    torch.set_num_threads(2)
    checkpoint = Path("ramp_training.pt")
    output = Path("ramp_policy.pt")
    if output.exists():
        raise FileExistsError(output)
    policy = load_policy("mixed_policy.pt")
    scores = train_policy(policy, steps=120, seed=200000, ramps=True,
                          checkpoint=checkpoint, resume=checkpoint.exists())
    torch.save(policy.state_dict(), output)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    print("Training hits:", sum(state["hits"]), "/", len(scores) * 32)
    print("Mean reward:", sum(scores) / len(scores))


if __name__ == "__main__":
    main()
