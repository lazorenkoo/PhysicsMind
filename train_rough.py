from copy import deepcopy
from pathlib import Path

import torch

from mechanics import mechanism_example
from physics import simulate
from policy import decode_move, encode_shot
from rough_policy import create_rough_policy, rough_features


def main():
    torch.set_num_threads(2)
    torch.manual_seed(53)
    output = Path("rough_policy.pt")
    if output.exists():
        raise FileExistsError(output)
    examples = [mechanism_example(5300000 + i, "combo", "rough") for i in range(3000)]
    levels = [level for level, move in examples]
    inputs = torch.tensor([rough_features(level) for level in levels])
    targets = torch.tensor([encode_shot(*pair) for pair in examples])
    validation = [mechanism_example(5400000 + i, "combo", "rough")[0] for i in range(400)]
    check = torch.tensor([rough_features(level) for level in validation])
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
            with torch.no_grad():
                moves = [decode_move(level, action) for level, action in
                         zip(validation, model(check).tolist())]
            hits = sum(move is not None and simulate(level, move).hit
                       for level, move in zip(validation, moves))
            print(epoch, hits)
            if hits > best:
                best = hits
                weights = deepcopy(model.state_dict())
    with output.open("xb") as file:
        torch.save(weights, file)


if __name__ == "__main__":
    main()
