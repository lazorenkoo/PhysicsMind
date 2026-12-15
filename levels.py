from pathlib import Path
from random import Random

import numpy as np

from examples import candidate_moves, features
from physics import Level, simulate


def find_solution(level):
    for platform in candidate_moves(level):
        if simulate(level, platform).hit:
            return platform
    return None


def generate_level(seed):
    rng = Random(seed)
    for _ in range(20):
        level = Level(
            ball=(rng.randint(100, 190), rng.randint(460, 550)),
            target=(rng.randint(490, 690), rng.randint(110, 270)),
            wall_x=rng.randint(300, 420),
            wall_height=rng.randint(90, 200),
        )
        if find_solution(level) is not None:
            return level
    raise RuntimeError(f"No solution found for seed {seed}")


def match_levels(count=10, seed=None, training_file=None):
    if training_file is None:
        training_file = Path(__file__).with_name("train.npz")

    seen = set()
    if Path(training_file).is_file():
        with np.load(training_file) as data:
            seen.update(map(tuple, data["inputs"][:, :7]))

    rng = Random(seed)
    levels = []
    while len(levels) < count:
        level = generate_level(rng.randrange(1000000, 1000000000))
        move = next(candidate_moves(level))
        key = tuple(np.array(features(level, move)[:7], dtype=np.float32))
        if key not in seen:
            seen.add(key)
            levels.append(level)
    return levels
