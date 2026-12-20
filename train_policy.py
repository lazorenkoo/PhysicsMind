import argparse
from math import dist
from pathlib import Path

import torch
from torch.distributions import Normal

from levels import generate_level
from mechanics import follows_slope, mechanism_level
from physics import simulate
from policy import create_policy, decode_move, observations, propose_move
from training_levels import mirror_level, training_level


def reward(level, move, combo=False):
    if move is None:
        return -1.0
    result = simulate(level, move, record=True)
    if result.hit:
        if combo and result.spring_launches and follows_slope(result.trajectory, level.walls[0]):
            return 3.0
        return 2.0
    closest = min(dist(point, level.target) for point in result.trajectory)
    return 1 / (1 + closest / 100)


def training_batch(start, size, stage):
    levels = []
    for i in range(size):
        if i % 4 == 0:
            level = generate_level(start + i)
        else:
            level = training_level(start + i, (i - i // 4 - 1) % (stage + 1))
            if (start + i) % 2:
                level = mirror_level(level)
        levels.append(level)
    return levels


def ramp_batch(start, size):
    levels = []
    for i in range(size):
        seed = start + i
        stage = (i // 4) % 4
        if i % 4 == 0:
            level = generate_level(seed)
        else:
            level = training_level(seed, stage, ramp=i % 4 != 1)
            if (i // 16 + i) % 2:
                level = mirror_level(level)
        levels.append(level)
    return levels


def mechanism_batch(start, size):
    levels = []
    for i in range(size):
        seed = start + i
        if i % 4 == 0:
            level = generate_level(seed)
        elif i % 4 == 1:
            level = training_level(seed, (i // 4) % 4)
            if (i // 16) % 2:
                level = mirror_level(level)
        elif i % 4 == 2:
            level = mechanism_level(seed, "spring")
        else:
            level = mechanism_level(seed, "soft")
        levels.append(level)
    return levels


def balanced_batch(start, size):
    split = size // 2
    return ramp_batch(start, split) + mechanism_batch(start + split, size - split)


def combo_batch(start, size):
    count = max(1, size // 4)
    levels = [mechanism_level(start + i, "combo") for i in range(count)]
    return levels + balanced_batch(start + count, size - count)


def varied_batch(start, size):
    count = size // 2
    surfaces = ("rough", "ice", "rough", "soft")
    levels = [mechanism_level(start + i, "combo", surfaces[i % 4])
              for i in range(count)]
    return levels + combo_batch(start + count, size - count)


def train_policy(policy, steps=120, batch_size=32, seed=42, checkpoint=None,
                 resume=False, stop_after=None, ramps=False, mechanisms=False, balanced=False,
                 combo=False, varied=False):
    if sum((ramps, mechanisms, balanced, combo, varied)) > 1:
        raise ValueError("Choose one training mode")
    fine_tune = ramps or mechanisms or balanced or combo or varied
    if steps < 1 or batch_size < 2:
        raise ValueError("Need at least one step and two shots per batch")
    torch.manual_seed(seed)
    policy.train()
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.00008 if fine_tune else 0.0005)
    scores = []
    hits = []
    if resume and not checkpoint:
        raise ValueError("Missing checkpoint path")
    if checkpoint:
        checkpoint = Path(checkpoint)
        temporary = checkpoint.with_suffix(".tmp.pt")
    config = (steps, batch_size, seed)
    if ramps:
        config += ('ramps',)
    if mechanisms:
        config += ('mechanisms',)
    if balanced:
        config += ('balanced',)
    if combo:
        config += ('combo',)
    if varied:
        config += ('varied',)
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Training settings differ from checkpoint")
        policy.load_state_dict(state["policy"])
        optimizer.load_state_dict(state["optimizer"])
        scores = state["scores"]
        hits = state["hits"]
        torch.set_rng_state(state["rng"])
    end = steps if stop_after is None else min(steps, len(scores) + stop_after)
    for step in range(len(scores), end):
        start = seed + step * batch_size
        stage = step * 4 // steps
        if varied:
            levels = varied_batch(start, batch_size)
        elif combo:
            levels = combo_batch(start, batch_size)
        elif balanced:
            levels = balanced_batch(start, batch_size)
        elif mechanisms:
            levels = mechanism_batch(start, batch_size)
        elif ramps:
            levels = ramp_batch(start, batch_size)
        else:
            levels = training_batch(start, batch_size, stage)
        means = policy(observations(levels))
        noise = 0.3 - 0.2 * step / steps
        distribution = Normal(means, noise * 0.4 if fine_tune else noise)
        actions = distribution.sample()
        moves = [decode_move(level, a) for level, a in zip(levels, actions.tolist())]
        combo_count = max(1, batch_size // 4) if combo else 0
        if varied:
            count = batch_size // 2
            combo_count = count + max(1, (batch_size - count) // 4)
        rewards = torch.tensor([reward(level, moves[i], i < combo_count)
                                for i, level in enumerate(levels)])
        advantage = rewards - rewards.mean()
        loss = -(distribution.log_prob(actions).sum(dim=1) * advantage).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        scores.append(rewards.mean().item())
        hits.append(int((rewards >= 2).sum()))
        if checkpoint and ((step + 1) % 10 == 0 or step + 1 == end):
            torch.save({
                "config": config,
                "scores": scores,
                "hits": hits,
                "policy": policy.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng": torch.get_rng_state(),
            }, temporary)
            temporary.replace(checkpoint)
    return scores


def evaluate_policy(policy, levels):
    policy.eval()
    hits = 0
    for level in levels:
        move = propose_move(policy, level)
        if move is not None and simulate(level, move).hit:
            hits += 1
    return hits


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    checkpoint = Path("mixed_training.pt")
    if args.resume and not checkpoint.exists():
        parser.error("No mixed_training.pt to resume")
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("--stop-after must be positive")
    if not args.resume and checkpoint.exists():
        previous = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if len(previous["scores"]) < previous["config"][0]:
            parser.error("Unfinished training found. Use --resume with matching --steps")

    torch.set_num_threads(2)
    torch.manual_seed(42)
    policy = create_policy()
    tests = []
    for stage in range(4):
        levels = [training_level(100000 + stage * 100 + i, stage) for i in range(50)]
        tests.append(levels)
    before = [evaluate_policy(policy, levels) for levels in tests]
    print("Before training:", before)
    scores = train_policy(policy, steps=args.steps, checkpoint=checkpoint,
                          resume=args.resume, stop_after=args.stop_after)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    total = len(scores) * state["config"][1]
    print(f"Steps: {len(scores)}/{args.steps}, mean reward: {sum(scores)/len(scores):.4f}")
    print(f"Training hits: {sum(state['hits'])}/{total}")
    if len(scores) < args.steps:
        print(f"Continue with --steps {args.steps} --resume")
        return
    output = "mixed_policy.pt" if Path("shot_policy.pt").exists() else "shot_policy.pt"
    torch.save(policy.state_dict(), output)
    after = [evaluate_policy(policy, levels) for levels in tests]
    print("After training:", after)
    total = sum(map(len, tests))
    print(f"Hits: {sum(before)}/{total} -> {sum(after)}/{total}")


if __name__ == "__main__":
    main()
