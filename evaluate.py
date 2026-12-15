import numpy as np

from levels import generate_level
from model import choose_move, load_model
from physics import Platform, simulate


def fixed_move(level):
    x = level.ball[0]
    angle = -15 if level.target[0] > x else 15
    return Platform(x, 160, angle)


def evaluate_fixed(filename="test.npz"):
    with np.load(filename) as data:
        seeds = np.unique(data["seeds"])

    hits = 0
    for seed in seeds:
        level = generate_level(int(seed))
        if simulate(level, fixed_move(level)).hit:
            hits += 1
    return hits, len(seeds)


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
    fixed_hits, count = evaluate_fixed()
    print(f"Fixed tilt: {fixed_hits}/{count} ({fixed_hits / count:.1%})")
