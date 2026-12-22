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


def cached_data(path, start, count):
    if count < 1:
        raise ValueError("Expected training examples")
    if not path.exists():
        inputs, targets = training_data(start, count)
        with path.open("xb") as file:
            torch.save({"version": 1, "start": start, "inputs": inputs, "targets": targets}, file)
        return inputs, targets

    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("version") != 1 or data.get("start") != start:
        raise ValueError("Wrong training cache version or seed")
    for name, width in (("inputs", 11), ("targets", 3)):
        values = data.get(name)
        if not isinstance(values, torch.Tensor) or values.shape != (count, width):
            raise ValueError(f"Unexpected shape for {name}")
        if values.dtype != torch.float32 or not torch.isfinite(values).all():
            raise ValueError(f"Invalid values in {name}")
    return data["inputs"], data["targets"]


def cached_batches(folder, start, count, size=500):
    if count < 1 or size < 1:
        raise ValueError("Expected positive batch sizes")
    folder.mkdir(parents=True, exist_ok=True)
    batches = []
    for offset in range(0, count, size):
        length = min(size, count - offset)
        path = folder / f"rough_v1_{start + offset}_{length}.pt"
        batches.append(cached_data(path, start + offset, length))
    inputs, targets = zip(*batches)
    return torch.cat(inputs), torch.cat(targets)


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
