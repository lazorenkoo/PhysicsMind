from random import Random

from physics import Level, Platform, simulate


def find_solution(level):
    x = level.ball[0]
    for y in (160, 220, 100):
        for angle in range(-10, -36, -1):
            platform = Platform(x, y, angle)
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
