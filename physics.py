from dataclasses import dataclass
from math import cos, radians, sin

import pymunk


WIDTH = 800
HEIGHT = 600
BALL_RADIUS = 12
WALL_WIDTH = 16
PLATFORM_LENGTH = 140
PLATFORM_RADIUS = 5
TIME_STEP = 1 / 120


@dataclass(frozen=True)
class Level:
    ball: tuple[float, float] = (150, 520)
    target: tuple[float, float] = (580, 180)
    target_radius: float = 32
    wall_x: float = 360
    wall_height: float = 110


@dataclass(frozen=True)
class Platform:
    x: float
    y: float
    angle: float

    def endpoints(self):
        angle = radians(self.angle)
        dx = cos(angle) * PLATFORM_LENGTH / 2
        dy = sin(angle) * PLATFORM_LENGTH / 2
        return (self.x - dx, self.y - dy), (self.x + dx, self.y + dy)


def add_platform(space, platform):
    start, end = platform.endpoints()
    board = pymunk.Segment(space.static_body, start, end, PLATFORM_RADIUS)
    board.elasticity = 1
    space.add(board)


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


def create_world(level, platform=None):
    space = pymunk.Space()
    space.gravity = (0, -900)

    add_obstacles(space, level)
    if platform is not None:
        add_platform(space, platform)

    ball = pymunk.Body()
    ball.position = level.ball
    shape = pymunk.Circle(ball, BALL_RADIUS)
    shape.mass = 1
    shape.elasticity = 0.9
    space.add(ball, shape)
    return space, ball


@dataclass
class Result:
    hit: bool
    trajectory: list[tuple[float, float]]


def simulate(level, platform=None, record=False):
    space, ball = create_world(level, platform)
    trajectory = [level.ball] if record else []
    max_steps = int(5 / TIME_STEP)

    for _ in range(max_steps):
        space.step(TIME_STEP)
        x, y = ball.position
        if record:
            trajectory.append((x, y))

        # The whole ball must fit inside the ring.
        distance = ball.position.get_distance(level.target)
        if distance + BALL_RADIUS <= level.target_radius:
            return Result(True, trajectory)

        if x < -BALL_RADIUS or x > WIDTH + BALL_RADIUS or y < -BALL_RADIUS:
            break

    return Result(False, trajectory)


def can_place(level, platform):
    for x, y in platform.endpoints():
        if x < PLATFORM_RADIUS or x > level.wall_x - WALL_WIDTH / 2 - PLATFORM_RADIUS:
            return False
        if y < PLATFORM_RADIUS or y >= level.ball[1] - BALL_RADIUS - PLATFORM_RADIUS:
            return False
    return True
