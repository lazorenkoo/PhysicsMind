from pathlib import Path

import numpy as np
import torch
from torch import nn

from model import create_model


def train(filename="train.npz", epochs=60, seed=42, learning_rate=0.003,
          batch_size=256, checkpoint_dir=None, interval=10):
    if epochs < 1 or batch_size < 1 or interval < 1:
        raise ValueError("Epochs, batch size and interval must be positive")
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    with np.load(filename) as data:
        inputs = torch.from_numpy(data["inputs"])
        labels = torch.from_numpy(data["labels"])

    torch.manual_seed(seed)
    model = create_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        total = 0
        for batch in torch.randperm(len(inputs)).split(batch_size):
            scores = model(inputs[batch]).squeeze(1)
            loss = loss_fn(scores, labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)

        if (epoch + 1) % interval == 0 or epoch + 1 == epochs:
            print(f"Epoch {epoch + 1}  Loss {total / len(inputs):.4f}")

            if checkpoint_dir is not None:
                path = checkpoint_dir / f"epoch-{epoch + 1:04}.pt"
                with path.open("xb") as file:
                    torch.save(model.state_dict(), file)

    return model


if __name__ == "__main__":
    torch.set_num_threads(2)
    model = train()
    torch.save(model.state_dict(), "model.pt")
