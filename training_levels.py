from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from random import Random

from physics import HEIGHT, WIDTH, MATERIALS, Level, Platform, Wall, can_place, simulate


def training_level(seed, stage=0, ramp=False):
    if stage not in range(4):
        raise ValueError("Stage must be 0 to 3")
    rng = Random(seed)
    for _ in range(60):
        x = rng.randint(100, 190)
        ball = (x, rng.randint(460, 560))
        move = Platform(x, rng.randint(90, 220), -rng.randint(10, 32))
        walls = []
        if ramp:
            y = rng.randint(130, 270)
            start = (x - rng.randint(15, 80), y + rng.randint(0, 40))
            end = (x + rng.randint(40, 130), y - rng.randint(0, 80))
            surface = rng.choice(("normal", "ice", "soft", "rubber", "rough"))
            walls.append(Wall(start, end, surface, width=rng.choice((8, 16, 24))))
            move = replace(move, y=rng.randint(150, 340))
        if stage >= 1:
            wx = rng.randint(285, 365)
            walls.append(Wall((wx, 0), (wx, rng.randint(65, 160))))
        if stage >= 2:
            y = rng.randint(80, 200)
            end = (570, y + rng.randint(-60, 60))
            walls.append(Wall((390, y), end, rng.choice(list(MATERIALS))))
        if stage >= 3:
            h = rng.randint(260, 440)
            walls.append(Wall((430, h), (490, h), "spring", spring_height=rng.randrange(80, 240, 20)))

        level = Level(ball=ball, walls=tuple(walls), target=(-100, -100))
        if not can_place(level, move):
            continue
        path = simulate(level, move, record=True).trajectory
        points = [p for p in path if 400 + stage * 55 < p[0] < WIDTH - 40 and 50 < p[1] < HEIGHT - 40]
        if not points:
            continue
        target = rng.choice(points)
        if any(w.collider().point_query(target).distance < level.target_radius for w in walls):
            continue
        level = replace(level, target=target)
        if simulate(level, move).hit:
            return level
    raise RuntimeError(f"No reachable target for seed {seed}, stage {stage}")


def run_shot(pair):
    level, platform = pair
    return simulate(level, platform)


def simulate_batch(pairs, workers=1):
    if workers < 1:
        raise ValueError("Expected at least one worker")
    if workers == 1:
        return [run_shot(pair) for pair in pairs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_shot, pairs))


def mirror_level(level):
    def flip(point):
        return WIDTH - point[0], point[1]

    walls = []
    for wall in level.walls:
        a, b = flip(wall.start), flip(wall.end)
        if wall.surface == "spring":
            a, b = b, a
        walls.append(replace(wall, start=a, end=b))
    return replace(level, ball=flip(level.ball), target=flip(level.target),
                   wall_x=WIDTH - level.wall_x, walls=tuple(walls))
