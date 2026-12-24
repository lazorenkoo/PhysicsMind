from collections import Counter

import torch

from compare_low_starts import LABELS
from lowered_ball import lowered_groups
from policy import load_rough_policy
from recovery_outcomes import summarize, transitions
from train_edits import flatten


def compare_drops(reference, candidate, start, count, drops):
    if not drops or len(set(drops)) != len(drops):
        raise ValueError("Expected distinct drops")
    total = Counter()
    for i, drop in enumerate(drops):
        levels = flatten(lowered_groups(start + i * count, count, drop=drop))
        changes = transitions(reference, candidate, levels)
        summarize(f"Drop {drop}", changes, LABELS)
        total.update(changes)
    return summarize("All drops", total, LABELS)


if __name__ == "__main__":
    torch.set_num_threads(2)
    original = load_rough_policy("rough_diagonal.pt", "varied_policy.pt")
    candidate = load_rough_policy("rough_lowered.pt", "varied_policy.pt")
    compare_drops(original, candidate, 11400000, 1200, (30, 35, 45, 50))
