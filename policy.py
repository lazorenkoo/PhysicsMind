from math import isfinite, cos, radians, sin, tanh

import numpy as np
import torch
from torch import nn

from level_map import CHANNELS, level_map
from physics import BALL_RADIUS, PLATFORM_LENGTH, PLATFORM_RADIUS, WIDTH, Platform, placement_error


def create_policy():
    return nn.Sequential(
        nn.Conv2d(len(CHANNELS), 16, 5, stride=2, padding=2),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 24, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(24, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 6 * 8, 64),
        nn.ReLU(),
        nn.Linear(64, 3),
    )


def policy_map(level):
    data = level_map(level)
    if level.target[0] < level.ball[0]:
        data = np.flip(data, axis=2)
        data[CHANNELS.index("belt_x")] *= -1
    return data


def observations(levels):
    return torch.from_numpy(np.stack([policy_map(level) for level in levels]))


def clear_obstacles(level, move):
    if not level.walls:
        return move
    angle = radians(move.angle)
    nx, ny = -sin(angle), cos(angle)
    lift = 0
    for wall in level.walls:
        if not wall.collider().segment_query(*move.endpoints(), PLATFORM_RADIUS):
            continue
        # Project the two wall ends onto the platform normal.
        gap = wall.width / 2 + PLATFORM_RADIUS + 0.1
        for x, y in (wall.start, wall.end):
            distance = (x - move.x) * nx + (y - move.y) * ny
            lift = max(lift, (distance + gap) / ny)
    if lift > PLATFORM_LENGTH / 2:
        return move
    return Platform(move.x, move.y + lift, move.angle)


def decode_shot(level, action, adjust=True):
    if not all(map(isfinite, action)):
        return None, "Invalid network output"
    offset, height, tilt = map(tanh, action)
    if level.target[0] < level.ball[0]:
        offset = -offset
        tilt = -tilt
    angle = tilt * 60
    half = PLATFORM_LENGTH / 2
    margin = half * cos(radians(angle)) + PLATFORM_RADIUS
    x = level.ball[0] + offset * (margin - PLATFORM_RADIUS)
    x = min(max(x, margin), WIDTH - margin)
    bottom = half * abs(sin(radians(angle))) + PLATFORM_RADIUS
    top = level.ball[1] - BALL_RADIUS - bottom - 1
    if top < bottom:
        return None, "Not enough room below ball for this angle"
    y = bottom + (height + 1) * (top - bottom) / 2
    move = Platform(x, y, angle)
    if adjust:
        move = clear_obstacles(level, move)
    error = placement_error(level, move)
    return (None if error else move), error


def decode_move(level, action):
    return decode_shot(level, action)[0]


@torch.inference_mode()
def propose_move(policy, level, explain=False):
    action = policy(observations([level]))[0]
    shot = decode_shot(level, action.tolist())
    return shot if explain else shot[0]


def load_policy(path):
    policy = create_policy()
    policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if not all(torch.isfinite(p).all() for p in policy.parameters()):
        raise ValueError("Invalid policy weights")
    return policy.eval()
