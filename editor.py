import json
from dataclasses import asdict, replace
from math import dist

from physics import (
    BALL_RADIUS, HEIGHT, PLATFORM_LENGTH, PLATFORM_RADIUS, WALL_WIDTH, WIDTH,
    Platform, can_place,
)


def pick_object(level, point):
    if dist(point, level.ball) <= BALL_RADIUS:
        return "ball"
    if dist(point, level.target) <= level.target_radius:
        return "target"
    x, y = point
    if abs(x - level.wall_x) <= WALL_WIDTH / 2 and 0 <= y <= level.wall_height:
        return "wall"
    return None


def move_object(level, name, point):
    x, y = point
    left = level.wall_x - WALL_WIDTH / 2
    right = level.wall_x + WALL_WIDTH / 2
    radius = level.target_radius
    if name == "ball":
        if BALL_RADIUS <= x <= left - BALL_RADIUS and BALL_RADIUS <= y <= HEIGHT - BALL_RADIUS:
            return replace(level, ball=point)
    if name == "target":
        if right + radius <= x <= WIDTH - radius and radius <= y <= HEIGHT - radius:
            return replace(level, target=point)
    if name == "wall":
        low = level.ball[0] + BALL_RADIUS + WALL_WIDTH / 2
        high = level.target[0] - radius - WALL_WIDTH / 2
        if low <= x <= high and 10 <= y <= HEIGHT:
            return replace(level, wall_x=x, wall_height=y)
    return level


def save_level(path, level, solution):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"level": asdict(level), "solution": asdict(solution)}
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def fit_platform(level, platform):
    if can_place(level, platform):
        return platform

    margin = PLATFORM_LENGTH / 2 + PLATFORM_RADIUS
    right = level.wall_x - WALL_WIDTH / 2 - margin
    x = min(max(level.ball[0], margin), right)
    flat = Platform(x, level.ball[1] // 3, 0)
    if can_place(level, flat):
        return flat
    return None
