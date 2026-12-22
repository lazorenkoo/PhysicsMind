import argparse
from copy import deepcopy
from pathlib import Path

import torch

from policy import decode_move, load_weights
from rough_policy import create_rough_policy, rough_features
from train_policy import reward
from train_rough import count_hits, validation_levels


def update(model, optimizer, levels, scale):
    inputs = torch.tensor([rough_features(level) for level in levels])
    means = model(inputs)
    noise = torch.randn_like(means)
    shift = noise * scale
    scores = []
    for actions in (means.detach() + shift, means.detach() - shift):
        scores.append(torch.tensor([reward(level, decode_move(level, action))
                                    for level, action in zip(levels, actions.tolist())]))
    advantage = scores[0] - scores[1]
    gradient = noise / scale
    loss = -(advantage * (gradient * means).sum(dim=1)).mean() / 2
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
    optimizer.step()


def train(original, levels, validation, steps=400, lr=0.00015, noise_scale=1.0):
    if not levels or not validation:
        raise ValueError("Missing training or validation levels")
    if steps < 1 or lr <= 0 or noise_scale <= 0:
        raise ValueError("Expected positive training settings")
    torch.manual_seed(62)
    model = deepcopy(original).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best = count_hits(original, validation)
    epoch = 0
    weights = deepcopy(original.state_dict())
    print("Initial hits", best)
    for step in range(1, steps + 1):
        batch = [levels[i] for i in torch.randperm(len(levels))[:32].tolist()]
        scale = torch.tensor([0.008, 0.025, 0.012]) * (1 - 0.65 * step / steps)
        update(model, optimizer, batch, scale * noise_scale)
        if step % 40 == 0 or step == steps:
            hits = count_hits(model, validation)
            print(step, hits)
            if hits > best:
                weights = deepcopy(model.state_dict())
                best, epoch = hits, step
    return weights, epoch, best


def run(refine=False):
    torch.set_num_threads(2)
    if refine:
        source = "rough_reward.pt"
        output = Path("rough_refined.pt")
        start = 6110000
    else:
        source = "rough_policy.pt"
        output = Path("rough_reward.pt")
        start = 6100000
    if output.exists():
        raise FileExistsError(output)
    original = load_weights(create_rough_policy(), source)
    levels = validation_levels(start, 1500)
    validation = validation_levels(6200000, 500)
    if refine:
        state, step, hits = train(original, levels, validation, lr=0.00006, noise_scale=0.6)
    else:
        state, step, hits = train(original, levels, validation)
    print("Selected", step, hits, "/", len(validation))
    with output.open("xb") as file:
        torch.save(state, file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refine", action="store_true", help="Continue from rough_reward.pt")
    run(parser.parse_args().refine)
