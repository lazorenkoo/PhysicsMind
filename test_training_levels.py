from unittest.mock import patch

import pytest

from physics import can_place, simulate
from training_levels import training_level


@pytest.mark.parametrize("stage", range(4))
def test_training_level(stage):
    with patch("training_levels.simulate", wraps=simulate) as check:
        level = training_level(42, stage)
    scene, move = check.call_args.args
    assert scene == level
    assert can_place(level, move)
    assert simulate(level, move).hit
    assert len(level.walls) == stage
    assert training_level(42, stage) == level
    assert training_level(43, stage) != level


def test_unknown_stage():
    with pytest.raises(ValueError):
        training_level(42, 4)
