import pytest

from mechanics import mechanism_example, mechanism_level
from physics import WIDTH, Level, Platform, can_place, simulate
from policy import decode_move, encode_shot
from training_levels import mirror_level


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


@pytest.mark.parametrize("material", ["ice", "rough", "soft"])
def test_example_action_roundtrip(material):
    level, move = mechanism_example(5000042, "combo", material)
    action = encode_shot(level, move)
    decoded = decode_move(level, action)
    assert decoded.x == pytest.approx(move.x)
    assert decoded.y == pytest.approx(move.y)
    assert decoded.angle == pytest.approx(move.angle)
    assert simulate(level, decoded).hit


def test_mirrored_actions_match():
    level = Level(walls=())
    move = Platform(172, 180, -22)
    reflected = Platform(WIDTH - move.x, move.y, -move.angle)
    action = encode_shot(level, move)
    assert encode_shot(mirror_level(level), reflected) == pytest.approx(action)
    assert decode_move(mirror_level(level), action).x == pytest.approx(reflected.x)


@pytest.mark.parametrize("move", [
    Platform(150, 100, 60),
    Platform(150, 5, 0),
    Platform(220, 100, 0),
])
def test_unrepresentable_action(move):
    with pytest.raises(ValueError):
        encode_shot(Level(walls=()), move)
