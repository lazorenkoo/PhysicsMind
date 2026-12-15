from functools import lru_cache
from math import cos, radians, sin

import numpy as np
from pymunk import Vec2d

from physics import TIME_STEP, Level, Platform, create_world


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
