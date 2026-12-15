import numpy as np
import pytest
import torch

from dataset import save_examples, split_levels
from evaluate import evaluate
from examples import candidate_moves
from model import choose_move, load_model
from physics import Level, simulate
from train import train


def test_best_move():
    level = Level()
    moves = list(candidate_moves(level))

    def scores(inputs):
        return inputs[:, 9:10] - inputs[:, 8:9]

    expected = max(moves, key=lambda move: move.angle / 60 - move.y / 600)
    assert choose_move(scores, level) == expected


def test_training(tmp_path):
    training, testing = split_levels(3, 2)
    train_file = tmp_path / "train.npz"
    test_file = tmp_path / "test.npz"
    weights = tmp_path / "model.pt"
    save_examples(train_file, training)
    save_examples(test_file, testing)

    model = train(train_file, epochs=2)
    torch.save(model.state_dict(), weights)
    restored = load_model(weights)
    assert not restored.training

    with np.load(test_file) as data:
        inputs = torch.from_numpy(data["inputs"])
        random_rate = data["labels"].mean()

    torch.testing.assert_close(model(inputs), restored(inputs))
    hits, total, baseline = evaluate(restored, test_file)
    assert total == len(testing)
    assert baseline == pytest.approx(random_rate)
    assert hits == sum(
        simulate(level, choose_move(model, level)).hit for level, _ in testing
    )
