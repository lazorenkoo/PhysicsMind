import torch

from examples import features
from physics import Platform, can_place, simulate


def grid_moves(level, angle, step=20):
    moves = []
    for y in range(step, int(level.ball[1]), step):
        for x in range(step, int(level.wall_x), step):
            move = Platform(x, y, angle)
            if can_place(level, move):
                moves.append(move)
    return moves


@torch.inference_mode()
def predict_map(model, level, moves):
    if not moves:
        return {}
    inputs = torch.tensor([features(level, move) for move in moves])
    scores = model(inputs).squeeze(1).sigmoid()
    return dict(zip(moves, scores.tolist()))


def check_map(level, moves):
    for move in moves:
        if simulate(level, move).hit:
            yield move
