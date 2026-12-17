from math import dist

import pytest

from physics import BALL_RADIUS, TIME_STEP, Level, Platform, Wall, can_place, simulate


def test_free_fall():
    level = Level()
    result = simulate(level, record=True)
    assert not result.hit
    assert result.trajectory[0] == level.ball
    assert result.trajectory[30][1] < level.ball[1]
    assert len(result.trajectory) == int(5 / TIME_STEP) + 1


@pytest.mark.parametrize("x, surface", [(150, 0), (360, 110)])
def test_bounce(x, surface):
    level = Level(ball=(x, 520))
    path = simulate(level, record=True).trajectory
    lowest = min(y for _, y in path[:130])
    assert surface < lowest < surface + BALL_RADIUS
    assert path[130][1] > lowest


def test_flat_platform():
    result = simulate(Level(), Platform(150, 160, 0), record=True)
    assert not result.hit
    assert all(x == pytest.approx(150) for x, y in result.trajectory)


def test_target_hit():
    level = Level()
    platform = Platform(150, 160, -11)
    result = simulate(level, platform, record=True)
    assert result.hit
    assert dist(result.trajectory[-1], level.target) + BALL_RADIUS <= level.target_radius
    assert result == simulate(level, platform, record=True)

    quick = simulate(level, platform)
    assert quick.hit
    assert quick.trajectory == []


def test_custom_walls():
    ramp = Wall((50, 200), (250, 160), "soft")
    level = Level(walls=(ramp, Wall((300, 0), (300, 300))))
    assert not can_place(level, Platform(150, 180, 0))
    assert not can_place(level, Platform(310, 100, 0))
    assert can_place(level, Platform(500, 100, 0))
    path = simulate(level, record=True).trajectory
    assert path[150][0] > 180
    assert max(y for x, y in path[110:160]) < 210


@pytest.mark.parametrize("height", [160, 350, 560])
@pytest.mark.parametrize("boost", [60, 180, 320])
def test_spring_height(height, boost):
    spring = Wall((120, 100), (180, 100), "spring", spring_height=boost)
    level = Level(ball=(150, height), walls=(spring,))
    path = simulate(level, record=True).trajectory
    landing = next(i for i, (_, y) in enumerate(path) if y <= 120.01)
    assert max(y for _, y in path[landing:]) == pytest.approx(120 + boost, abs=1)


def test_spring_from_below():
    spring = Wall((120, 100), (180, 100), "spring")
    level = Level(ball=(150, 50), walls=(spring,))
    from physics import create_world
    space, ball = create_world(level)
    ball.velocity = (0, 400)
    for _ in range(30):
        space.step(TIME_STEP)
        assert ball.position.y < 100


def test_surface_speed():
    from physics import create_world
    speeds = {}
    for surface in ("ice", "soft", "rough"):
        wall = Wall((40, 100), (700, 100), surface)
        level = Level(ball=(100, 121), walls=(wall,))
        space, ball = create_world(level)
        ball.velocity = (200, 0)
        for _ in range(120):
            space.step(TIME_STEP)
        speeds[surface] = ball.velocity.x
    assert speeds["ice"] > 180
    assert speeds["rough"] < 30 < speeds["soft"] < speeds["ice"]


def test_rubber_bounce():
    peaks = {}
    for surface in ("normal", "rubber"):
        wall = Wall((40, 100), (300, 100), surface)
        path = simulate(Level(ball=(150, 320), walls=(wall,)), record=True).trajectory
        peaks[surface] = max(y for x, y in path[85:180])
    assert peaks["rubber"] > peaks["normal"] + 50


@pytest.mark.parametrize("surface, direction", [("belt", 1), ("reverse belt", -1)])
@pytest.mark.parametrize("reverse", [True, False])
def test_conveyor(surface, direction, reverse):
    a, b = (100, 150), (700, 150)
    if reverse:
        a, b = b, a
        direction *= -1
    level = Level(ball=(400, 200), walls=(Wall(a, b, surface),))
    path = simulate(level, record=True).trajectory
    x, y = path[180]
    assert (x - 400) * direction > 50
    assert y == pytest.approx(170, abs=1)
