from copy import deepcopy
from pathlib import Path

import torch
from torch.nn.functional import smooth_l1_loss

from compare_combo import comparison_sets
from compare_varied import surface_groups
from mechanics import mechanism_example
from policy import encode_shot, load_policy, observations
from train_policy import balanced_batch, evaluate_policy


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


def train_examples(teacher, validation, output, steps=180, interval=20):
    if output.exists():
        raise FileExistsError(output)
    if not validation or steps < 1 or interval < 1:
        raise ValueError("Expected validation levels and positive steps and interval")
    policy = deepcopy(teacher)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.00005)
    best = evaluate_policy(policy, validation)
    best_step = 0
    weights = deepcopy(policy.state_dict())
    print("Initial hits", best)
    for step in range(1, steps + 1):
        policy.train()
        training_step(policy, teacher, optimizer, 5100000 + 32 * (step - 1))
        if step % interval == 0 or step == steps:
            hits = evaluate_policy(policy, validation)
            print("Step", step, "hits", hits)
            if hits > best:
                best = hits
                best_step = step
                weights = deepcopy(policy.state_dict())
    with output.open("xb") as file:
        torch.save(weights, file)
    return best_step, best


def main():
    torch.set_num_threads(2)
    teacher = load_policy("varied_policy.pt")
    groups = comparison_sets(5200000, 40)
    groups.update(surface_groups(5210000, 80))
    validation = [level for levels in groups.values() for level in levels]
    step, hits = train_examples(teacher, validation, Path("examples_policy.pt"))
    print("Selected step", step, "validation", hits, "/", len(validation))


if __name__ == "__main__":
    main()
