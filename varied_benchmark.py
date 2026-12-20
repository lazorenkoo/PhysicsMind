import torch

from combo_benchmark import measure_combo
from mechanics import mechanism_level
from policy import load_policy
from training_levels import mirror_level


SURFACES = ("soft", "ice", "rough")


def varied_sets(seed, count):
    if count < 1:
        raise ValueError("Expected at least one level per surface")
    groups = {}
    for index, material in enumerate(SURFACES):
        start = seed + index * count
        right = [mechanism_level(start + i, "combo", material) for i in range(count)]
        groups[material + " right"] = right
        groups[material + " left"] = [mirror_level(level) for level in right]
    return groups


def compare_surfaces(policies, groups):
    for group, levels in groups.items():
        for name, policy in policies.items():
            counts = measure_combo(policy, levels)
            print(group, name, "hits", counts["hits"], "/", counts["total"],
                  "both hits", counts["both_hits"], "required", counts["required_both"],
                  "invalid", counts["invalid"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    names = ("balanced", "combo")
    policies = {name: load_policy(f"{name}_policy.pt") for name in names}
    compare_surfaces(policies, varied_sets(4000000, 200))
