from evaluate import fixed_move
from physics import Level, Platform


def test_fixed_move():
    level = Level(ball=(180, 500))
    assert fixed_move(level) == Platform(180, 160, -15)

    left = Level(ball=(180, 500), target=(60, 120))
    assert fixed_move(left) == Platform(180, 160, 15)
