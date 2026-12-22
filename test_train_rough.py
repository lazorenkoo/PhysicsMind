from unittest.mock import Mock

import pytest
import torch

from rough_policy import rough_features
from train_rough import count_hits, training_data, validation_levels


def test_rough_targets_replay():
    inputs, targets = training_data(6000000, 6)
    levels = validation_levels(6000000, 6)
    assert inputs.shape == (6, 11)
    assert targets.shape == (6, 3)
    assert torch.equal(inputs, torch.tensor([rough_features(level) for level in levels]))
    model = Mock(return_value=targets)
    assert count_hits(model, levels) == 6
    model.assert_called_once()


@pytest.mark.parametrize("generate", [training_data, validation_levels])
def test_empty_rough_set(generate):
    with pytest.raises(ValueError):
        generate(6000000, 0)


def test_cached_batches(tmp_path, monkeypatch):
    from train_rough import cached_batches

    expected = training_data(6000000, 3)
    batches = cached_batches(tmp_path, 6000000, 3, size=2)
    assert len(list(tmp_path.glob("*.pt"))) == 2
    monkeypatch.setattr("train_rough.training_data", Mock(side_effect=AssertionError))
    loaded = cached_batches(tmp_path, 6000000, 3, size=2)
    for result in (batches, loaded):
        assert all(torch.equal(a, b) for a, b in zip(expected, result))


def test_cache_mismatch(tmp_path):
    from train_rough import cached_data

    path = tmp_path / "data.pt"
    cached_data(path, 6000000, 2)
    with pytest.raises(ValueError, match="seed"):
        cached_data(path, 6000001, 2)
    with pytest.raises(ValueError, match="shape"):
        cached_data(path, 6000000, 1)
    data = torch.load(path, weights_only=True)
    data["targets"][0, 0] = float("nan")
    torch.save(data, path)
    with pytest.raises(ValueError, match="Invalid values"):
        cached_data(path, 6000000, 2)


def test_centered_training():
    from tune_rough import fit

    inputs, targets = training_data(6000000, 4)
    validation = validation_levels(6000010, 2)
    first, epoch, hits = fit(inputs, targets, validation, epochs=2)
    second, _, _ = fit(inputs, targets, validation, epochs=2)
    assert epoch == 2 and 0 <= hits <= 2
    assert all(torch.equal(first[key], second[key]) for key in first)
    assert torch.count_nonzero(first["4.weight"][0]) == 0
    assert first["4.bias"][0] == 0
    targets[0, 0] = 0.1
    with pytest.raises(ValueError, match="centered"):
        fit(inputs, targets, validation, epochs=2)


def test_reward_selection(monkeypatch):
    from reinforce_rough import train
    from rough_policy import create_rough_policy

    model = create_rough_policy()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    levels = validation_levels(6000020, 4)
    monkeypatch.setattr("reinforce_rough.count_hits", Mock(side_effect=[3, 2]))
    weights, step, hits = train(model, levels, levels, steps=1)
    assert (step, hits) == (0, 3)
    for key, value in initial.items():
        assert torch.equal(weights[key], value)
        assert torch.equal(model.state_dict()[key], value)
