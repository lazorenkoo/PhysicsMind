import pytest

from mechanics import mechanism_example, mechanism_level
from physics import can_place, simulate


@pytest.mark.parametrize("surface, material", [
    ("soft", None),
    ("spring", None),
    ("combo", None),
    ("combo", "ice"),
    ("combo", "rough"),
    ("combo", "soft"),
])
def test_example_matches_playable_level(surface, material):
    for seed in range(5000000, 5000005):
        level, move = mechanism_example(seed, surface, material)
        assert level == mechanism_level(seed, surface, material)
        assert can_place(level, move)
        assert simulate(level, move).hit
        assert mechanism_example(seed, surface, material) == (level, move)
