from dataclasses import replace
from unittest.mock import patch

import pytest

from mechanics import follows_slope, mechanism_level
from physics import simulate


@pytest.mark.parametrize("surface", ["spring", "soft"])
def test_reference_shot_needs_wall(surface):
    with patch("mechanics.simulate", wraps=simulate) as check:
        level = mechanism_level(32, surface)
    move = check.call_args.args[1]
    result = simulate(level, move, record=True)
    assert result.hit
    assert not simulate(replace(level, walls=()), move).hit
    assert level == mechanism_level(32, surface)
    if surface == "soft":
        assert follows_slope(result.trajectory, level.walls[0])
    else:
        assert result.spring_launches > 0


@pytest.mark.parametrize("surface", ["spring", "soft"])
def test_mechanism_counts(surface):
    from mechanics_benchmark import measure
    with patch("mechanics.simulate", wraps=simulate) as check:
        level = mechanism_level(47, surface)
    move = check.call_args.args[1]
    with patch("mechanics_benchmark.propose_move", side_effect=[move, None]):
        stats = measure(None, [level, level])
    assert stats == dict(total=2, invalid=1, hits=1, used=1, used_hits=1, lost_without=1)


def test_mechanism_batch():
    from levels import generate_level
    from train_policy import mechanism_batch
    from training_levels import training_level

    levels = mechanism_batch(500, 5)
    assert levels == [generate_level(500), training_level(501, 0),
                      mechanism_level(502, "spring"), mechanism_level(503, "soft"),
                      generate_level(504)]
