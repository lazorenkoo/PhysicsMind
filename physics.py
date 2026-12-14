from dataclasses import dataclass

import pymunk


WIDTH = 800
HEIGHT = 600
BALL_RADIUS = 12
TIME_STEP = 1 / 120


@dataclass(frozen=True)
class Level:
    ball: tuple[float, float] = (150, 520)
    target: tuple[float, float] = (580, 180)
    target_radius: float = 32
    wall_x: float = 360
    wall_height: float = 110


def create_world(level):
    space = pymunk.Space()
    space.gravity = (0, -900)

    ball = pymunk.Body()
    ball.position = level.ball
    shape = pymunk.Circle(ball, BALL_RADIUS)
    shape.mass = 1
    shape.elasticity = 0.9
    space.add(ball, shape)
    return space, ball
