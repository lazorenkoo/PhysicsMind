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


def train(original, levels, validation, steps=400):
    torch.manual_seed(62)
    model = deepcopy(original).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.00015)
    best = count_hits(original, validation)
    epoch = 0
    weights = deepcopy(original.state_dict())
    print("Initial hits", best)
    for step in range(1, steps + 1):
        batch = [levels[i] for i in torch.randperm(len(levels))[:32].tolist()]
        scale = torch.tensor([0.008, 0.025, 0.012]) * (1 - 0.65 * step / steps)
        update(model, optimizer, batch, scale)
        if step % 40 == 0 or step == steps:
            hits = count_hits(model, validation)
            print(step, hits)
            if hits > best:
                weights = deepcopy(model.state_dict())
                best, epoch = hits, step
    return weights, epoch, best


if __name__ == "__main__":
    torch.set_num_threads(2)
    output = Path("rough_reward.pt")
    if output.exists():
        raise FileExistsError(output)
    original = load_weights(create_rough_policy(), "rough_policy.pt")
    levels = validation_levels(6100000, 1500)
    validation = validation_levels(6200000, 500)
    state, step, hits = train(original, levels, validation)
    print("Selected", step, hits, "/", len(validation))
    with output.open("xb") as file:
        torch.save(state, file)
