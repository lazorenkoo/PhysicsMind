import torch
from torch import nn

from examples import candidate_moves, features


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
