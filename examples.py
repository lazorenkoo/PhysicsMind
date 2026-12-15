from physics import HEIGHT, WIDTH, Level, Platform, simulate


def candidate_moves(level):
    x = level.ball[0]
    for y in (160, 220, 100):
        for angle in range(-10, -36, -1):
            yield Platform(x, y, angle)


def features(level: Level, move: Platform):
    x, y = level.ball
    target_x, target_y = level.target
    return (
        x / WIDTH,
        y / HEIGHT,
        target_x / WIDTH,
        target_y / HEIGHT,
        level.target_radius / HEIGHT,
        level.wall_x / WIDTH,
        level.wall_height / HEIGHT,
        move.x / WIDTH,
        move.y / HEIGHT,
        move.angle / 60,
    )


def collect_examples(level):
    for move in candidate_moves(level):
        result = simulate(level, move)
        yield features(level, move), int(result.hit)
