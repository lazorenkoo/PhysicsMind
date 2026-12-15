from functools import lru_cache
from math import cos, radians, sin

import numpy as np
from pymunk import Segment, Vec2d

from physics import BALL_RADIUS, PLATFORM_RADIUS, WALL_WIDTH, WIDTH, TIME_STEP, Level, Platform, create_world


def bounce_features(normal, speed):
    x, y = normal
    return [1, speed, speed * x * y, speed * y * y]


@lru_cache(maxsize=1)
def train_bounce():
    inputs = []
    velocities = []
    for height in (100, 220, 350):
        for angle in range(-60, 61, 10):
            space, ball = create_world(Level(), Platform(150, height, angle))
            normal = (-sin(radians(angle)), cos(radians(angle)))
            for _ in range(150):
                speed = -ball.velocity.y
                space.step(TIME_STEP)
                if ball.velocity.y > -speed:
                    inputs.append(bounce_features(normal, speed))
                    velocities.append(tuple(ball.velocity))
                    break

    return np.linalg.lstsq(inputs, velocities, rcond=None)[0]


def predict_bounce(normal, speed):
    vx, vy = bounce_features(normal, speed) @ train_bounce()
    return Vec2d(float(vx), float(vy))


@lru_cache(maxsize=1)
def predict_path(level, platform):
    space, _ = create_world(level)
    board = Segment(space.static_body, *platform.endpoints(), PLATFORM_RADIUS)
    board.cache_bb()
    position = Vec2d(*level.ball)
    velocity = Vec2d(0, 0)
    path = [level.ball]
    bounced = False

    for _ in range(int(5 / TIME_STEP)):
        position += velocity * TIME_STEP
        path.append(tuple(position))
        if position.get_distance(level.target) + BALL_RADIUS <= level.target_radius:
            break
        if not 0 <= position.x <= WIDTH or position.y <= BALL_RADIUS:
            break

        dx = max(0, abs(position.x - level.wall_x) - WALL_WIDTH / 2)
        dy = max(0, position.y - level.wall_height)
        if dx * dx + dy * dy <= BALL_RADIUS ** 2:
            break

        contact = board.point_query(position)
        if contact.distance < BALL_RADIUS and velocity.dot(contact.gradient) < 0:
            if bounced:
                break
            velocity = predict_bounce(contact.gradient, -velocity.y)
            bounced = True
        else:
            velocity += space.gravity * TIME_STEP
    return path
