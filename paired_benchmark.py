from math import comb

import torch

from mechanics_benchmark import benchmark_sets
from physics import simulate
from policy import load_policy, propose_move


def hit(policy, level):
    move = propose_move(policy, level)
    return move is not None and simulate(level, move).hit


def paired_counts(reference, candidate, levels):
    counts = [0, 0, 0, 0]
    for level in levels:
        old = hit(reference, level)
        new = hit(candidate, level)
        counts[2 * old + new] += 1
    return counts


def mcnemar_exact(wins, losses):
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / (2 ** n))


def report(group, counts, old_name="Mechanics", new_name="Balanced"):
    neither, wins, losses, both = counts
    print(group, "levels", sum(counts), old_name, losses + both,
          new_name, wins + both, "wins", wins, "losses", losses,
          "both", both, "neither", neither, "p", mcnemar_exact(wins, losses))


def main():
    torch.set_num_threads(2)
    reference = load_policy("mechanics_policy.pt")
    candidate = load_policy("balanced_policy.pt")
    total = [0] * 4
    for group, levels in benchmark_sets(2700000, 1000).items():
        counts = paired_counts(reference, candidate, levels)
        report(group, counts)
        total = [a + b for a, b in zip(total, counts)]
    report("Overall", total)


if __name__ == "__main__":
    main()
