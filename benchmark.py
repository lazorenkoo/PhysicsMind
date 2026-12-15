from datetime import datetime
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from evaluate import evaluate, evaluate_fixed
from experiments import save_run
from model import load_model
from train import train


def level_keys(filename):
    with np.load(filename) as data:
        return set(map(tuple, data["inputs"][:, :7]))


def run_experiment(train_file="train.npz", test_file="test.npz", epochs=60,
                   interval=10, seed=42, learning_rate=0.003, batch_size=256,
                   output="checkpoints", database="experiments.sqlite3"):
    if not level_keys(train_file).isdisjoint(level_keys(test_file)):
        raise ValueError("Training and test levels overlap")
    test_id = sha256(Path(test_file).read_bytes()).hexdigest()
    fixed_hits, count = evaluate_fixed(test_file)
    if not count:
        raise ValueError("No test levels")

    folder = Path(output) / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    train(train_file, epochs, seed, learning_rate, batch_size, folder, interval)

    for epoch in range(interval, epochs + interval, interval):
        number = min(epoch, epochs)
        weights = folder / f"epoch-{number:04}.pt"
        model = load_model(weights)
        hits, total, random_rate = evaluate(model, test_file)
        save_run(weights, number, seed, learning_rate, batch_size, test_id,
                 hits, total, fixed_hits, random_rate, database)
        print(f"Epoch {number}  Hits {hits}/{total} ({hits / total:.1%})")

    print(f"Fixed tilt {fixed_hits / count:.1%}  Random {random_rate:.1%}")
    return folder


if __name__ == "__main__":
    torch.set_num_threads(2)
    run_experiment()
