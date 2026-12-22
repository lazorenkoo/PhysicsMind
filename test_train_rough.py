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
