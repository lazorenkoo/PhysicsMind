import numpy as np

from levels import generate_level
from model import choose_move, load_model
from physics import simulate


def evaluate(model, filename="test.npz"):
    with np.load(filename) as data:
        seeds = data["seeds"]
        labels = data["labels"]

    levels = np.unique(seeds)
    hits = 0
    random_rates = []
    for seed in levels:
        level = generate_level(int(seed))
        move = choose_move(model, level)
        if simulate(level, move).hit:
            hits += 1

        # A uniform random move wins as often as the fraction of valid hits.
        random_rates.append(labels[seeds == seed].mean())

    return hits, len(levels), float(np.mean(random_rates))


if __name__ == "__main__":
    model = load_model()
    hits, total, random_rate = evaluate(model)
    print(f"Model: {hits}/{total} ({hits / total:.1%})")
    print(f"Random (expected): {random_rate:.1%}")
