import pygame
import pytest

from game import can_place, draw_scene, screen_point
from physics import HEIGHT, WIDTH, Level, Platform


@pytest.mark.parametrize("platform", [
    Platform(50, 160, 0),
    Platform(300, 160, 0),
    Platform(150, 25, -45),
    Platform(150, 480, 45),
])
def test_invalid_placement(platform):
    assert not can_place(Level(), platform)


def test_trail_reset():
    level = Level()
    platform = Platform(150, 160, -11)
    assert can_place(level, platform)
    screen = pygame.Surface((WIDTH, HEIGHT))
    point = screen_point(level.ball)
    ball = (150, 400)
    draw_scene(screen, level, platform, ball, [level.ball, ball])
    assert screen.get_at(point) == pygame.Color("#7dd3fc")

    draw_scene(screen, level, platform, level.ball)
    assert screen.get_at(point) == pygame.Color("#fb5267")
    assert screen.get_at(screen_point(ball)) == pygame.Color("#101827")
