from pathlib import Path

import torch

from mechanics_benchmark import benchmark_sets, compare_policies
from policy import load_policy
from validate_ramps import select_policy


def main():
    torch.set_num_threads(2)
    output = Path("balanced_policy.pt")
    validation = benchmark_sets(2500000, 80)
    levels = [level for group in validation.values() for level in group]
    policy = load_policy("mechanics_policy.pt")
    step, hits = select_policy(policy, levels, output, balanced=True)
    print("Selected step", step, "validation", hits, "/", len(levels))
    names = ("validated", "mechanics", "balanced")
    policies = {name: load_policy(f"{name}_policy.pt") for name in names}
    compare_policies(policies, benchmark_sets(2600000, 200))


if __name__ == "__main__":
    main()
