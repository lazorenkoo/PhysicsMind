from pathlib import Path
from pickle import UnpicklingError
from math import atanh, isfinite, cos, radians, sin, tanh

import numpy as np
import torch
from torch import nn

from rough_policy import create_rough_policy, rough_features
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
    left, right = move.endpoints()
    lift = 0
    clear = []
    for wall in level.walls:
        shape = wall.collider()
        if not shape.segment_query(left, right, PLATFORM_RADIUS):
            clear.append((wall, shape))
            continue
        gap = wall.width / 2 + PLATFORM_RADIUS + 0.1
        # Only the part within reach of the platform can block it.
        (x, y), (end_x, end_y) = sorted((wall.start, wall.end))
        low, high = 0, 1
        if end_x > x:
            low = max(0, (left[0] - gap - x) / (end_x - x))
            high = min(1, (right[0] + gap - x) / (end_x - x))
        for t in (low, high):
            dx = x + t * (end_x - x) - move.x
            dy = y + t * (end_y - y) - move.y
            lift = max(lift, (dx * nx + dy * ny + gap) / ny)
    if not 0 < lift <= PLATFORM_LENGTH / 2:
        return move
    raised = Platform(move.x, move.y + lift, move.angle)
    for wall, shape in clear:
        for start, end in zip(move.endpoints(), raised.endpoints()):
            if shape.segment_query(start, end, PLATFORM_RADIUS):
                return move
        # Short obstacles can lie entirely inside the swept area.
        for x, y in (wall.start, wall.end):
            distance = (x - move.x) * nx + (y - move.y) * ny
            if left[0] <= x <= right[0] and 0 <= distance <= lift * ny:
                return move
    return raised


def shot_bounds(level, angle):
    half = PLATFORM_LENGTH / 2
    reach = half * cos(radians(angle))
    bottom = half * abs(sin(radians(angle))) + PLATFORM_RADIUS
    top = level.ball[1] - BALL_RADIUS - bottom - 1
    return reach, bottom, top


def encode_shot(level, move):
    if not -60 < move.angle < 60 or placement_error(level, move):
        raise ValueError("Invalid training platform")
    reach, bottom, top = shot_bounds(level, move.angle)
    if not bottom < move.y < top:
        raise ValueError("Training height outside action range")
    offset = (move.x - level.ball[0]) / reach
    if not -1 < offset < 1:
        raise ValueError("Training offset outside action range")
    height = 2 * (move.y - bottom) / (top - bottom) - 1
    tilt = move.angle / 60
    if level.target[0] < level.ball[0]:
        offset = -offset
        tilt = -tilt
    return atanh(offset), atanh(height), atanh(tilt)


def decode_shot(level, action, adjust=True):
    if not all(map(isfinite, action)):
        return None, "Invalid network output"
    offset, height, tilt = map(tanh, action)
    if level.target[0] < level.ball[0]:
        offset = -offset
        tilt = -tilt
    angle = tilt * 60
    reach, bottom, top = shot_bounds(level, angle)
    margin = reach + PLATFORM_RADIUS
    x = level.ball[0] + offset * reach
    x = min(max(x, margin), WIDTH - margin)
    if top < bottom:
        return None, "Not enough room below ball for this angle"
    y = bottom + (height + 1) * (top - bottom) / 2
    move = Platform(x, y, angle)
    if adjust:
        move = clear_obstacles(level, move)
    error = placement_error(level, move)
    if error:
        return None, error
    note = f"lift +{move.y - y:.1f}px" if move.y > y else None
    return move, note


def decode_move(level, action):
    return decode_shot(level, action)[0]


@torch.inference_mode()
def propose_move(policy, level, explain=False):
    if isinstance(policy, RoughPolicy):
        action = policy(level)
    else:
        action = policy(observations([level]))[0]
    shot = decode_shot(level, action.tolist())
    return shot if explain else shot[0]


class RoughPolicy(nn.Module):
    def __init__(self, specialist, varied):
        super().__init__()
        self.specialist = specialist
        self.varied = varied

    def forward(self, level):
        features = rough_features(level)
        if features is None:
            return self.varied(observations([level]))[0]
        inputs = torch.tensor([features], dtype=torch.float32)
        return self.specialist(inputs)[0]


def load_policy(path):
    return load_weights(create_policy(), path)


def load_specialist(path, prefer_refined):
    path = Path(path)
    if prefer_refined and path.name == "rough_policy.pt":
        versions = (
            "rough_drops.pt", "rough_lowered.pt", "rough_diagonal.pt",
            "rough_precision.pt", "rough_recovery.pt", "rough_combined.pt",
            "rough_ball.pt", "rough_refined.pt",
        )
        for name in versions:
            candidate = path.with_name(name)
            if candidate.is_file():
                try:
                    return load_weights(create_rough_policy(), candidate)
                except WeightError:
                    continue
    return load_weights(create_rough_policy(), path)


def load_rough_policy(path, varied_path, *, prefer_refined=True):
    specialist = load_specialist(path, prefer_refined)
    return RoughPolicy(specialist, load_policy(varied_path)).eval()


class WeightError(ValueError):
    def __init__(self, path):
        self.filename = Path(path).name
        super().__init__(f"Invalid policy weights in {self.filename}")


def load_weights(policy, path):
    try:
        policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    except (OSError, RuntimeError, EOFError, UnpicklingError, ValueError,
            TypeError, IndexError, KeyError) as error:
        raise WeightError(path) from error
    if not all(torch.isfinite(p).all() for p in policy.parameters()):
        raise WeightError(path)
    return policy.eval()
