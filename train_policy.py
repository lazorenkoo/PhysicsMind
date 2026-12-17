from math import dist

import torch
from torch.distributions import Normal

from physics import simulate
from policy import decode_move, observations
from training_levels import training_level


def reward(level, move):
    if move is None:
        return -1.0
    result = simulate(level, move, record=True)
    if result.hit:
        return 2.0
    closest = min(dist(point, level.target) for point in result.trajectory)
    return 1 / (1 + closest / 100)


def train_policy(policy, steps=120, batch_size=32, seed=42):
    if steps < 1 or batch_size < 2:
        raise ValueError("Need at least one step and two shots per batch")
    torch.manual_seed(seed)
    policy.train()
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.0005)
    scores = []
    for step in range(steps):
        start = seed + step * batch_size
        stage = step * 4 // steps
        levels = [training_level(start + i, i % (stage + 1)) for i in range(batch_size)]
        means = policy(observations(levels))
        noise = 0.3 - 0.2 * step / steps
        distribution = Normal(means, noise)
        actions = distribution.sample()
        moves = [decode_move(level, a) for level, a in zip(levels, actions.tolist())]
        rewards = torch.tensor([reward(level, m) for level, m in zip(levels, moves)])
        advantage = rewards - rewards.mean()
        loss = -(distribution.log_prob(actions).sum(dim=1) * advantage).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        scores.append(rewards.mean().item())
    return scores
