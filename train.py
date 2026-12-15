import numpy as np
import torch
from torch import nn

from model import create_model


def train(filename="train.npz", epochs=60):
    with np.load(filename) as data:
        inputs = torch.from_numpy(data["inputs"])
        labels = torch.from_numpy(data["labels"])

    torch.manual_seed(42)
    model = create_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        total = 0
        for batch in torch.randperm(len(inputs)).split(256):
            scores = model(inputs[batch]).squeeze(1)
            loss = loss_fn(scores, labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}  Loss {total / len(inputs):.4f}")

    return model


if __name__ == "__main__":
    torch.set_num_threads(2)
    model = train()
    torch.save(model.state_dict(), "model.pt")
