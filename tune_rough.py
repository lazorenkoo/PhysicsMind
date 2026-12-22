from copy import deepcopy
from pathlib import Path

import torch

from policy import load_weights
from rough_policy import create_rough_policy
from train_rough import cached_batches, count_hits, validation_levels


def fit(inputs, targets, validation, epochs=120, angle_weight=4, centered=True):
    if epochs < 1 or not validation or angle_weight <= 0:
        raise ValueError("Invalid training settings")
    if centered and torch.any(targets[:, 0] != 0):
        raise ValueError("Expected centered shots")
    torch.manual_seed(61)
    model = create_rough_policy()
    if centered:
        with torch.no_grad():
            model[-1].weight[0].zero_()
            model[-1].bias[0].zero_()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00005)
    weights = torch.tensor([1.0, 1.0, angle_weight])
    best = -1
    for epoch in range(1, epochs + 1):
        for batch in torch.randperm(len(inputs)).split(64):
            errors = model(inputs[batch]) - targets[batch]
            loss = (errors.square() * weights).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
        if epoch % 10 == 0 or epoch == epochs:
            hits = count_hits(model, validation)
            print(epoch, hits)
            if hits > best:
                best = hits
                best_epoch = epoch
                state = deepcopy(model.state_dict())
    return state, best_epoch, best


def main():
    torch.set_num_threads(2)
    output = Path("rough_centered.pt")
    if output.exists():
        raise FileExistsError(output)
    inputs, targets = cached_batches(Path(".rough_cache"), 6100000, 6000)
    validation = validation_levels(6200000, 500)
    original = load_weights(create_rough_policy(), "rough_policy.pt")
    print("Original hits", count_hits(original, validation))
    state, epoch, hits = fit(inputs, targets, validation)
    print("Selected", epoch, hits, "/", len(validation))
    with output.open("xb") as file:
        torch.save(state, file)


if __name__ == "__main__":
    main()
