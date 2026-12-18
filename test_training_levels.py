from unittest.mock import patch

import pytest

from physics import Level, Platform, can_place, simulate
from training_levels import simulate_batch, training_level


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


def test_parallel_shots():
    pairs = [(Level(), Platform(150, 160, -11)), (Level(), Platform(150, 160, 0))]
    for stage in range(4):
        level = training_level(19, stage)
        pairs.append((level, Platform(level.ball[0], 150, -20)))
    expected = simulate_batch(pairs)
    assert expected[0].hit and not expected[1].hit
    assert simulate_batch(pairs, workers=2) == expected


def test_batch_limits():
    assert simulate_batch([]) == []
    with pytest.raises(ValueError):
        simulate_batch([], workers=0)


def test_mirror_level():
    from training_levels import mirror_level
    level = training_level(47, 3)
    flipped = mirror_level(level)
    assert flipped.ball[0] > flipped.target[0]
    assert flipped.walls[-1].start[0] < flipped.walls[-1].end[0]
    assert mirror_level(flipped).walls == level.walls
    assert mirror_level(flipped).target == pytest.approx(level.target)


@pytest.mark.parametrize("stage", range(4))
def test_reachable_ramp(stage):
    with patch("training_levels.simulate", wraps=simulate) as check:
        level = training_level(347, stage, ramp=True)
    scene, move = check.call_args.args
    assert scene == level
    assert can_place(level, move) and simulate(level, move).hit
    assert level.walls[0].start[0] < level.ball[0] < level.walls[0].end[0]
