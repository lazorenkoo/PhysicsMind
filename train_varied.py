from pathlib import Path

import torch

from compare_combo import comparison_sets
from mechanics import mechanism_level
from policy import load_policy
from validate_ramps import select_policy
from varied_benchmark import SURFACES


def main():
    torch.set_num_threads(2)
    output = Path("varied_policy.pt")
    validation = [mechanism_level(4200000 + i, "combo", SURFACES[i % 3])
                  for i in range(240)]
    for levels in comparison_sets(4210000, 40).values():
        validation.extend(levels)
    policy = load_policy("combo_policy.pt")
    step, hits = select_policy(policy, validation, output, varied=True)
    print("Selected step", step, "validation", hits, "/", len(validation))


if __name__ == "__main__":
    main()
