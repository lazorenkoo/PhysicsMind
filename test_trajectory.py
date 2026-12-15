from math import dist

import pytest

from physics import BALL_RADIUS, WALL_WIDTH, Level, Platform, simulate
from trajectory import predict_path


@pytest.mark.parametrize("angle", [-11, -32, 30, -50, 0])
def test_first_bounce(angle):
    level = Level()
    platform = Platform(150, 160, angle)
    prediction = predict_path(level, platform)
    actual = simulate(level, platform, record=True)
    assert prediction[0] == level.ball
    assert len(prediction) > 120
    assert max(dist(a, b) for a, b in zip(prediction, actual.trajectory)) < 2

    x, y = prediction[-1]
    if angle in (-11, -32):
        assert actual.hit
        assert dist((x, y), level.target) <= level.target_radius - BALL_RADIUS
    elif angle == 30:
        assert x <= 0
    elif angle == -50:
        assert x <= level.wall_x - WALL_WIDTH / 2
        assert y <= level.wall_height + BALL_RADIUS
    else:
        assert x == pytest.approx(level.ball[0])
        assert y > platform.y


def test_missed_platform():
    level = Level()
    prediction = predict_path(level, Platform(265, 160, -20))
    assert all(x == level.ball[0] for x, y in prediction)
    assert prediction[-1][1] <= BALL_RADIUS
