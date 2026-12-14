from dataclasses import dataclass

import pymunk


WIDTH = 800
HEIGHT = 600
BALL_RADIUS = 12
WALL_WIDTH = 16
TIME_STEP = 1 / 120


@dataclass(frozen=True)
class Level:
    ball: tuple[float, float] = (150, 520)
    target: tuple[float, float] = (580, 180)
    target_radius: float = 32
    wall_x: float = 360
    wall_height: float = 110


def add_obstacles(space, level):
    floor = pymunk.Segment(space.static_body, (0, 0), (WIDTH, 0), 0)
    floor.elasticity = 0.4
    floor.friction = 0.8

    left = level.wall_x - WALL_WIDTH / 2
    right = level.wall_x + WALL_WIDTH / 2
    wall = pymunk.Poly(space.static_body, [
        (left, 0),
        (right, 0),
        (right, level.wall_height),
        (left, level.wall_height),
    ])
    wall.elasticity = 0.7
    wall.friction = 0.5
    space.add(floor, wall)


def create_world(level):
    space = pymunk.Space()
    space.gravity = (0, -900)

    add_obstacles(space, level)
    ball = pymunk.Body()
    ball.position = level.ball
    shape = pymunk.Circle(ball, BALL_RADIUS)
    shape.mass = 1
    shape.elasticity = 0.9
    space.add(ball, shape)
    return space, ball
