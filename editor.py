import json
from dataclasses import asdict, replace
from math import dist, isfinite

from physics import (
    BALL_RADIUS, HEIGHT, PLATFORM_LENGTH, PLATFORM_RADIUS, WALL_WIDTH, WIDTH,
    MATERIALS, Level, Platform, Wall, can_place,
)


def pick_object(level, point):
    if dist(point, level.ball) <= BALL_RADIUS:
        return "ball"
    if dist(point, level.target) <= level.target_radius:
        return "target"
    x, y = point
    if level.walls is None and abs(x - level.wall_x) <= WALL_WIDTH / 2 and 0 <= y <= level.wall_height:
        return "wall"
    return None


def move_object(level, name, point):
    x, y = point
    left = level.wall_x - WALL_WIDTH / 2
    right = level.wall_x + WALL_WIDTH / 2
    radius = level.target_radius
    if level.walls is not None:
        left, right = WIDTH, 0
        if name == "ball" and any(w.collider().point_query(point).distance < BALL_RADIUS for w in level.walls):
            return level
    if name == "ball":
        if BALL_RADIUS <= x <= left - BALL_RADIUS and BALL_RADIUS <= y <= HEIGHT - BALL_RADIUS:
            return replace(level, ball=point)
    if name == "target":
        if right + radius <= x <= WIDTH - radius and radius <= y <= HEIGHT - radius:
            return replace(level, target=point)
    if name == "wall":
        low = level.ball[0] + BALL_RADIUS + WALL_WIDTH / 2
        high = level.target[0] - radius - WALL_WIDTH / 2
        if low <= x <= high and 10 <= y <= HEIGHT:
            return replace(level, wall_x=x, wall_height=y)
    return level


def save_level(path, level, solution, draft=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    key = "platform" if draft else "solution"
    data = {"level": asdict(level), key: asdict(solution)}
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def fit_platform(level, platform):
    if can_place(level, platform):
        return platform

    margin = PLATFORM_LENGTH / 2 + PLATFORM_RADIUS
    right = level.wall_x - WALL_WIDTH / 2 - margin
    if level.walls is not None:
        right = WIDTH - margin
    x = min(max(level.ball[0], margin), right)
    flat = Platform(x, level.ball[1] // 3, 0)
    if can_place(level, flat):
        return flat
    if level.walls is not None:
        for y in range(10, int(level.ball[1]), 40):
            for cx in range(int(margin), int(right) + 1, 60):
                if can_place(level, Platform(cx, y, 0)):
                    return Platform(cx, y, 0)
    return None


def wall_drag(level, point):
    walls = level.segments()
    for i in reversed(range(len(walls))):
        wall = walls[i]
        for end in ("start", "end"):
            if dist(point, getattr(wall, end)) <= 10:
                return i, "move" if wall.surface == "spring" else end, point
        if wall.collider().point_query(point).distance <= 0:
            return i, "move", point
    return len(walls), "new", point


def edit_wall(level, drag, point, action=None):
    i, part, origin = drag
    walls = list(level.segments())
    if action:
        if part == "new":
            return level
        if action == "delete":
            walls.pop(i)
        elif walls[i].surface == "spring":
            return level
        else:
            choices = list(MATERIALS)
            index = choices.index(walls[i].surface)
            surface = choices[(index + 1) % len(choices)]
            walls[i] = replace(walls[i], surface=surface)
        return replace(level, walls=tuple(walls))

    if part == "new":
        wall = Wall(origin, point)
    elif part == "move":
        dx, dy = point[0] - origin[0], point[1] - origin[1]
        a, b = walls[i].start, walls[i].end
        wall = replace(walls[i], start=(a[0]+dx, a[1]+dy), end=(b[0]+dx, b[1]+dy))
    else:
        wall = replace(walls[i], **{part: point})

    for x, y in (wall.start, wall.end):
        if not (0 <= x <= WIDTH and 0 <= y <= HEIGHT):
            return level
    if dist(wall.start, wall.end) < 16:
        return level
    if wall.collider().point_query(level.ball).distance < BALL_RADIUS:
        return level
    walls[i:i+1] = [wall]
    return replace(level, walls=tuple(walls))


def add_spring(level, point):
    x, y = point
    if not (38 <= x <= WIDTH - 38 and 8 <= y <= HEIGHT - 8):
        return level
    spring = Wall((x - 30, y), (x + 30, y), "spring")
    if spring.collider().point_query(level.ball).distance < BALL_RADIUS:
        return level
    return replace(level, walls=level.segments() + (spring,))


def duplicate_wall(level, point):
    i, part, origin = wall_drag(level, point)
    if part == "new":
        return level
    walls = level.segments()
    for dx, dy in ((24, 24), (-24, -24), (24, -24), (-24, 24)):
        moved = edit_wall(level, (i, "move", origin), (point[0]+dx, point[1]+dy))
        if moved != level and moved.walls[i] not in walls:
            return replace(level, walls=walls + (moved.walls[i],))
    return level


def read_point(point, margin=0):
    x, y = point
    if not (margin <= x <= WIDTH - margin and margin <= y <= HEIGHT - margin):
        raise ValueError("Point outside level")
    return x, y


def load_level(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        scene = data["level"]
        level = Level(**scene)
        if not BALL_RADIUS <= level.target_radius <= HEIGHT / 2:
            raise ValueError("Invalid target size")
        if not 0 < level.wall_x < WIDTH or not 0 < level.wall_height <= HEIGHT:
            raise ValueError("Invalid wall")
        ball = read_point(level.ball, BALL_RADIUS)
        target = read_point(level.target, level.target_radius)
        walls = None
        if level.walls is not None:
            walls = []
            for item in level.walls:
                a = read_point(item["start"])
                b = read_point(item["end"])
                surface = item["surface"]
                if surface not in (*MATERIALS, "spring") or dist(a, b) < 16:
                    raise ValueError("Invalid segment")
                if surface == "spring" and b != (a[0] + 60, a[1]):
                    raise ValueError("Invalid spring")
                wall = Wall(**dict(item, start=a, end=b))
                if wall.collider().point_query(ball).distance < BALL_RADIUS:
                    raise ValueError("Blocked ball")
                walls.append(wall)
            walls = tuple(walls)
        level = replace(level, ball=ball, target=target, walls=walls)
        platform = Platform(**data.get("platform", data.get("solution")))
        if not all(map(isfinite, (platform.x, platform.y, platform.angle))) or not can_place(level, platform):
            raise ValueError("Invalid platform")
        return level, platform
    except (TypeError, KeyError, OverflowError) as error:
        raise ValueError("Invalid level data") from error


GRID_STEP = 20


def snap(point):
    return tuple(round(n / GRID_STEP) * GRID_STEP for n in point)


def grid_drag(level, drag, point):
    i, part, origin = drag
    if part == "new":
        return (i, part, snap(origin)), snap(point)
    if part != "move":
        return drag, snap(point)

    wall = level.segments()[i]
    x, y = wall.start
    if wall.surface == "spring":
        x = (x + wall.end[0]) / 2
    dx = origin[0] - x
    dy = origin[1] - y
    a, b = snap((point[0] - dx, point[1] - dy))
    return drag, (a + dx, b + dy)


def adjust_wall(level, point, steps):
    i, part, _ = wall_drag(level, point)
    if part == "new":
        return level
    walls = list(level.segments())
    wall = walls[i]
    if wall.surface == "spring":
        height = max(20, min(HEIGHT, wall.spring_height + steps * 20))
        walls[i] = replace(wall, spring_height=height)
    else:
        width = max(4, min(64, wall.width + steps * 2))
        walls[i] = replace(wall, width=width)
        if walls[i].collider().point_query(level.ball).distance < BALL_RADIUS:
            return level
    return replace(level, walls=tuple(walls))
