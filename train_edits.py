import argparse
from pathlib import Path

import torch

from compare_edits import apply_edit, edited_groups
from compare_refined import rough_levels
from policy import load_weights
from reinforce_rough import train
from rough_policy import create_rough_policy, rough_features
from train_rough import count_hits


def mixed_groups(start, count):
    if count < 1:
        raise ValueError("Expected levels in each group")
    groups = edited_groups(start, count, distances=(10, 25, 40), spring_steps=(1, 2))
    groups["unchanged"] = rough_levels(start + 3 * count, count)
    for name, levels in groups.items():
        if any(rough_features(level) is None for level in levels):
            raise ValueError(f"Unexpected geometry in {name}")
    return groups


def flatten(groups):
    return [level for levels in groups.values() for level in levels]


def group_hits(model, groups):
    return {name: count_hits(model, levels) for name, levels in groups.items()}


def ball_groups(start, count):
    groups = mixed_groups(start, count)
    extra = rough_levels(start + 4 * count, 4 * count)
    groups["unchanged"].extend(extra[:count])
    for i, level in enumerate(extra[count:]):
        distance = (10, 25, 40)[(i // 4) % 3]
        direction = 1 if i % 4 < 2 else -1
        groups["ball"].append(apply_edit(level, "ball", direction * distance))
    return groups


def train_edits(output, steps=400, focus_ball=False):
    if output.exists():
        raise FileExistsError(output)
    original = load_weights(create_rough_policy(), "rough_refined.pt")
    if focus_ball:
        training = ball_groups(7110000, 384)
        lr, noise = 0.00015, 1.0
    else:
        training = mixed_groups(7100000, 480)
        lr, noise = 0.00008, 0.7
    validation = mixed_groups(7200000, 144)
    print("Refined", group_hits(original, validation))
    state, step, hits = train(original, flatten(training), flatten(validation),
                              steps=steps, lr=lr, noise_scale=noise)
    selected = create_rough_policy()
    selected.load_state_dict(state)
    scores = group_hits(selected.eval(), validation)
    print("Selected", step, scores, hits, "/", len(flatten(validation)))
    with output.open("xb") as file:
        torch.save(state, file)
    return step, scores


def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--ball", action="store_true", help="Focus on changes to ball height")
    if parser.parse_args(args).ball:
        train_edits(Path("rough_ball.pt"), steps=600, focus_ball=True)
    else:
        train_edits(Path("rough_edits.pt"))


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
