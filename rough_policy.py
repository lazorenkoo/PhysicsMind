from torch import nn


def rough_features(level):
    walls = level.walls or ()
    if len(walls) != 2 or {wall.surface for wall in walls} != {"rough", "spring"}:
        return None
    slope, spring = sorted(walls, key=lambda wall: wall.surface)
    x, y = level.ball
    direction = 1 if level.target[0] > x else -1
    a, b = sorted((slope.start, slope.end),
                  key=lambda p: direction * p[0])
    length = direction * (b[0] - a[0])
    drop = a[1] - b[1]
    center = (spring.start[0] + spring.end[0]) / 2
    if not (length > 0 and drop > 0 and 0 < direction * (a[0] - x)
            and direction * (b[0] - center) < 0 and direction * (level.target[0] - center) > 0):
        return None
    return [(y - 500) / 50, (direction * (a[0] - x) - 200) / 100,
            (a[1] - 240) / 80, (length - 160) / 40, (drop - 60) / 30,
            (slope.width - 16) / 8, (direction * (center - b[0]) - 80) / 60,
            (spring.start[1] - 120) / 80, (spring.spring_height - 220) / 80,
            (direction * (level.target[0] - center) - 120) / 100,
            (level.target[1] - 300) / 150]


def create_rough_policy():
    return nn.Sequential(nn.Linear(11, 64), nn.SiLU(), nn.Linear(64, 64),
                         nn.SiLU(), nn.Linear(64, 3))
