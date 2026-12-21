from dataclasses import replace
from random import Random

from physics import BALL_RADIUS, Level, Platform, Wall, can_place, simulate


def follows_slope(path, wall):
    shape = wall.collider()
    start = None
    for i, point in enumerate(path):
        gap = shape.point_query(point).distance - BALL_RADIUS
        if abs(gap) > 2:
            start = None
        elif start is None:
            start = i
        elif i - start >= 12 and abs(point[0] - path[start][0]) >= 40:
            return True
    return False


def varied_slope(cx, cy, material, rng):
    length = rng.randrange(120, 201, 20)
    drop = rng.randrange(30, 91, 10)
    width = rng.choice((8, 16, 24))
    y = cy - BALL_RADIUS - width // 2 + round(30 * drop / length)
    return Wall((cx-30, y), (cx-30+length, y-drop), material, width=width)


def mechanism_level(seed, surface, slope_material=None):
    level, _ = mechanism_example(seed, surface, slope_material)
    return level


def mechanism_example(seed, surface, slope_material=None):
    if slope_material is not None:
        if surface != "combo" or slope_material not in ("soft", "ice", "rough"):
            raise ValueError("Expected a supported combo slope")
    if surface not in ("spring", "soft", "combo"):
        raise ValueError("Unknown mechanism")
    rng = Random(seed)
    attempts = 180 if slope_material else 60
    for _ in range(attempts):
        x = rng.randint(100, 160)
        move = Platform(x, rng.randint(100, 190), -rng.randint(10, 23))
        empty = Level(ball=(x, rng.randint(450, 550)), walls=(), target=(-100, -100))
        path = simulate(empty, move, record=True).trajectory
        landing = [(a, b) for (_, prev), (a, b) in zip(path, path[1:])
                   if 310 < a < 480 and 170 < b < 320 and b < prev]
        if not landing:
            continue
        cx, cy = map(round, rng.choice(landing))
        if surface == "spring":
            wall = Wall((cx-30, cy-20), (cx+30, cy-20), surface,
                        spring_height=rng.randrange(100, 240, 20))
        elif slope_material is not None:
            wall = varied_slope(cx, cy, slope_material, rng)
        else:
            wall = Wall((cx-30, cy-10), (cx+120, cy-70), "soft")
        level = replace(empty, walls=(wall,))
        if not can_place(level, move):
            continue
        flight = simulate(level, move, record=True).trajectory
        if surface == "combo":
            combo = add_spring_after_slope(level, move, flight, rng)
            if combo is not None:
                return combo, move
            continue
        shape = wall.collider()
        targets = [p for p in flight if cx + 90 < p[0] < 760 and 48 < p[1] < 560
                   and shape.point_query(p).distance > level.target_radius]
        if not targets:
            continue
        level = replace(level, target=rng.choice(targets))
        result = simulate(level, move, record=True)
        if not result.hit or simulate(replace(level, walls=()), move).hit:
            continue
        if surface == "spring" and not result.spring_launches:
            continue
        if surface == "soft" and not follows_slope(result.trajectory, wall):
            continue
        return level, move
    raise RuntimeError(f"No {surface} level for seed {seed}")


def add_spring_after_slope(level, move, flight, rng):
    slope, = level.walls
    if not follows_slope(flight, slope):
        return None
    points = [(x, y) for x, y in flight
              if slope.end[0] + 45 < x < 640 and 65 < y < slope.end[1]]
    if not points:
        return None
    x, y = map(round, rng.choice(points))
    spring = Wall((x-30, y-20), (x+30, y-20), "spring",
                  spring_height=rng.randrange(140, 320, 20))
    level = replace(level, walls=(slope, spring))
    result = simulate(level, move, record=True)
    if not result.spring_launches:
        return None
    targets = [point for point in result.trajectory
               if x + 65 < point[0] < 760 and y + 80 < point[1] < 560]
    if not targets:
        return None
    level = replace(level, target=rng.choice(targets))
    for walls in ((), (slope,), (spring,)):
        if simulate(replace(level, walls=walls), move).hit:
            return None
    return level
