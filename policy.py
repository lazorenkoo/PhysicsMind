from math import isfinite, cos, radians, sin, tanh

import numpy as np
import torch
from torch import nn

from level_map import CHANNELS, level_map
from physics import BALL_RADIUS, PLATFORM_LENGTH, PLATFORM_RADIUS, WIDTH, Platform, can_place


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


def decode_move(level, action):
    if not all(map(isfinite, action)):
        return None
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
        return None
    y = bottom + (height + 1) * (top - bottom) / 2
    move = Platform(x, y, angle)
    return move if can_place(level, move) else None


@torch.inference_mode()
def propose_move(policy, level):
    action = policy(observations([level]))[0]
    return decode_move(level, action.tolist())


def load_policy(path):
    policy = create_policy()
    policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if not all(torch.isfinite(p).all() for p in policy.parameters()):
        raise ValueError("Invalid policy weights")
    return policy.eval()
