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
