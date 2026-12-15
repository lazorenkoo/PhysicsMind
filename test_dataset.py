import numpy as np
import pytest

from dataset import save_examples, split_levels
from examples import candidate_moves, features
from physics import simulate


def test_split_levels():
    train, test = split_levels(5, 2)
    assert len(train) == 5
    assert len(test) == 2
    assert set(dict(train)).isdisjoint(dict(test))
    assert (train, test) == split_levels(5, 2)


def test_duplicate_level(monkeypatch):
    first, second = split_levels(1, 1)
    levels = [first[0][0], first[0][0], second[0][0]]
    monkeypatch.setattr("dataset.generate_level", lambda seed: levels[seed])
    train, test = split_levels(1, 1, first_seed=0)
    assert train == [(levels[0], 0)]
    assert test == [(levels[2], 2)]


@pytest.mark.parametrize("counts", [(0, 1), (1, 0), (-1, 2)])
def test_invalid_split(counts):
    with pytest.raises(ValueError):
        split_levels(*counts)


def test_saved_examples(tmp_path):
    train, _ = split_levels(2, 1)
    filename = tmp_path / "shots.npz"
    save_examples(filename, train)
    with np.load(filename) as data:
        inputs = data["inputs"]
        labels = data["labels"]
        seeds = data["seeds"]

    assert inputs.dtype == labels.dtype == np.float32
    assert len(inputs) == len(labels) == len(seeds)
    for level, seed in train:
        moves = list(candidate_moves(level))
        expected = [features(level, move) for move in moves]
        hits = [simulate(level, move).hit for move in moves]
        np.testing.assert_allclose(inputs[seeds == seed], expected)
        np.testing.assert_array_equal(labels[seeds == seed], hits)
