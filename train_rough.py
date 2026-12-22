from copy import deepcopy
from pathlib import Path

import torch

from mechanics import mechanism_example
from physics import simulate
from policy import decode_move, encode_shot
from rough_policy import create_rough_policy, rough_features


def training_data(start, count):
    if count < 1:
        raise ValueError("Expected training examples")
    inputs = []
    targets = []
    for seed in range(start, start + count):
        level, move = mechanism_example(seed, "combo", "rough")
        inputs.append(rough_features(level))
        targets.append(encode_shot(level, move))
    return torch.tensor(inputs), torch.tensor(targets)


def validation_levels(start, count):
    if count < 1:
        raise ValueError("Expected validation levels")
    return [mechanism_example(seed, "combo", "rough")[0]
            for seed in range(start, start + count)]


@torch.inference_mode()
def count_hits(model, levels):
    inputs = torch.tensor([rough_features(level) for level in levels])
    actions = model(inputs).tolist()
    hits = 0
    for level, action in zip(levels, actions, strict=True):
        move = decode_move(level, action)
        if move is not None and simulate(level, move).hit:
            hits += 1
    return hits


def main():
    torch.set_num_threads(2)
    torch.manual_seed(53)
    output = Path("rough_policy.pt")
    if output.exists():
        raise FileExistsError(output)
    inputs, targets = training_data(5300000, 3000)
    validation = validation_levels(5400000, 400)
    model = create_rough_policy()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    best = -1
    for epoch in range(1, 101):
        for batch in torch.randperm(len(inputs)).split(64):
            loss = (model(inputs[batch]) - targets[batch]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % 10 == 0:
            hits = count_hits(model, validation)
            print(epoch, hits)
            if hits > best:
                best = hits
                weights = deepcopy(model.state_dict())
    with output.open("xb") as file:
        torch.save(weights, file)


if __name__ == "__main__":
    main()
