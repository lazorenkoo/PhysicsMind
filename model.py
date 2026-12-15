from math import dist

import torch
from torch import nn

from examples import candidate_moves, features
from physics import BALL_RADIUS, PLATFORM_RADIUS, WALL_WIDTH, Platform, can_place
from trajectory import predict_path


def create_model():
    return nn.Sequential(
        nn.Linear(10, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )


def load_model(filename="model.pt"):
    model = create_model()
    weights = torch.load(filename, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()
    return model


@torch.inference_mode()
def choose_move(model, level):
    moves = list(candidate_moves(level))
    inputs = torch.tensor([features(level, move) for move in moves])
    scores = model(inputs).squeeze(1)
    return moves[scores.argmax().item()]


def edited_moves(level):
    x, height = level.ball
    right = level.wall_x - WALL_WIDTH / 2 - PLATFORM_RADIUS
    for angle in range(-4, -46, -1):
        half = Platform(0, 0, angle).endpoints()[1][0]
        center = min(max(x, half + PLATFORM_RADIUS), right - half)
        for percent in range(10, 91, 10):
            move = Platform(center, round(height * percent / 100), angle)
            if can_place(level, move):
                yield move


@torch.inference_mode()
def choose_edited_move(model, level, fallback):
    moves = [fallback, *edited_moves(level)]
    inputs = torch.tensor([features(level, move) for move in moves])
    ranking = model(inputs).squeeze(1).argsort(descending=True)
    best = fallback
    closest = float("inf")
    for index in ranking.tolist():
        move = moves[index]
        path = predict_path(level, move)
        distance = min(dist(point, level.target) for point in path)
        if distance < closest:
            closest = distance
            best = move
        if distance < level.target_radius - BALL_RADIUS - 1:
            break
    return best
