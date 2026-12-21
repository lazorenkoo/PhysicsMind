import torch
from torch.nn.functional import smooth_l1_loss

from mechanics import mechanism_example
from policy import encode_shot, observations
from train_policy import balanced_batch


def example_batch(start, size):
    materials = ("rough", "ice", "rough", "soft", "rough", None)
    levels = []
    actions = []
    for i in range(size):
        material = materials[(start + i) % len(materials)]
        level, move = mechanism_example(start + i, "combo", material)
        levels.append(level)
        actions.append(encode_shot(level, move))
    return levels, torch.tensor(actions, dtype=torch.float32)


def training_step(policy, teacher, optimizer, start, size=16):
    levels, targets = example_batch(start, size)
    previous = balanced_batch(start + size, size)
    inputs = observations(levels + previous)
    with torch.no_grad():
        old_actions = teacher(inputs[size:])
    predictions = policy(inputs)
    examples = smooth_l1_loss(predictions[:size], targets, beta=0.05)
    previous_loss = smooth_l1_loss(predictions[size:], old_actions, beta=0.05)
    loss = examples + previous_loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
