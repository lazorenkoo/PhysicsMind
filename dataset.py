import numpy as np

from examples import collect_examples
from levels import generate_level


def split_levels(train_count, test_count, first_seed=10000):
    if train_count < 1 or test_count < 1:
        raise ValueError("Both sets need at least one level")

    levels = {}
    seed = first_seed
    while len(levels) < train_count + test_count:
        level = generate_level(seed)
        if level not in levels:
            levels[level] = seed
        seed += 1

    items = list(levels.items())
    return items[:train_count], items[train_count:]


def save_examples(filename, levels):
    inputs = []
    labels = []
    seeds = []
    for level, seed in levels:
        for features, hit in collect_examples(level):
            inputs.append(features)
            labels.append(hit)
            seeds.append(seed)

    np.savez_compressed(
        filename,
        inputs=np.array(inputs, dtype=np.float32),
        labels=np.array(labels, dtype=np.float32),
        seeds=np.array(seeds),
    )


if __name__ == "__main__":
    train, test = split_levels(200, 50)
    save_examples("train.npz", train)
    save_examples("test.npz", test)
