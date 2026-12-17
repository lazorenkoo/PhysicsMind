import numpy as np

from physics import BALL_RADIUS, HEIGHT, WIDTH, MATERIALS, WALL_WIDTH


CHANNELS = ("ball", "target", *MATERIALS, "spring", "belt_x", "belt_y", "width")
ROWS, COLS = 96, 128
CELL = WIDTH / COLS
X = (np.arange(COLS) + 0.5) * CELL
Y = HEIGHT - (np.arange(ROWS)[:, None] + 0.5) * CELL


def level_map(level):
    result = np.zeros((len(CHANNELS), ROWS, COLS), dtype=np.float32)
    layers = dict(zip(CHANNELS, result))
    for name, point, radius in (("ball", level.ball, BALL_RADIUS),
                                ("target", level.target, level.target_radius)):
        layers[name][:] = (X - point[0])**2 + (Y - point[1])**2 <= radius**2

    if level.walls is None:
        mask = (abs(X - level.wall_x) <= WALL_WIDTH / 2) & (Y <= level.wall_height)
        layers["normal"][mask] = 1
        layers["width"][mask] = WALL_WIDTH / 64
        return result

    for wall in level.walls:
        x, y = wall.start
        dx, dy = wall.end[0] - x, wall.end[1] - y
        length = np.hypot(dx, dy)
        if length == 0:
            continue
        t = np.clip(((X - x) * dx + (Y - y) * dy) / length**2, 0, 1)
        distance = (X - x - t * dx)**2 + (Y - y - t * dy)**2
        # Keep thin walls visible at the reduced resolution.
        mask = distance <= max(wall.width / 2, CELL / 2)**2
        layers[wall.surface][mask] = 1
        layers["width"][mask] = wall.width / 64
        if wall.surface == "spring":
            layers["spring"][mask] = wall.spring_height / HEIGHT
        if wall.surface in ("belt", "reverse belt"):
            sign = 1 if wall.surface == "belt" else -1
            layers["belt_x"][mask] = sign * dx / length
            layers["belt_y"][mask] = sign * dy / length
    return result
