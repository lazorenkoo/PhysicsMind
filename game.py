from datetime import datetime
from math import dist
from pathlib import Path

import pygame

from editor import adjust_wall, GRID_STEP, grid_drag, snap
from editor import add_spring, duplicate_wall, edit_wall, wall_drag, fit_platform, move_object, pick_object, save_level, load_level
from levels import generate_level, match_levels
from match import Match, play_round
from mechanics import follows_slope, mechanism_level
from replay import save_round
from trajectory import predict_path
from physics import (
    BALL_RADIUS, HEIGHT, PLATFORM_RADIUS, WALL_WIDTH, WIDTH, Level, Platform,
    TIME_STEP, can_place, simulate,
)


WALL_COLORS = {
    "normal": "#64748b", "soft": "#2dd4bf", "ice": "#bae6fd",
    "belt": "#487bb5", "reverse belt": "#487bb5",
    "rubber": "#e879f9", "rough": "#b78760", "spring": "#f97316",
}


def screen_point(point):
    x, y = point
    return round(x), HEIGHT - round(y)


def draw_prediction(screen, path):
    start = pygame.Vector2(screen_point(path[0]))
    remaining = 10
    visible = True
    for point in path[1:]:
        end = pygame.Vector2(point[0], HEIGHT - point[1])
        distance = start.distance_to(end)
        while distance > 0:
            length = min(distance, remaining)
            stop = start.lerp(end, length / distance)
            if visible:
                pygame.draw.aaline(screen, "#f5abff", start, stop)
            start = stop
            remaining -= length
            distance -= length
            if remaining == 0:
                visible = not visible
                remaining = 10 if visible else 7
        start = end


def draw_trail(screen, path, color):
    for point in path[::5]:
        pygame.draw.circle(screen, color, screen_point(point), 2)


def draw_belt(screen, a, b):
    start = pygame.Vector2(a)
    direction = pygame.Vector2(b) - start
    count = max(1, int(direction.length() / 28))
    step = direction / count
    tip = direction.normalize() * 4
    side = tip.rotate(90)
    for i in range(count):
        center = start + step * (i + 0.5)
        points = [center - tip + side, center + tip, center - tip - side]
        pygame.draw.lines(screen, "white", False, points, 2)


def draw_scene(screen, level, platform, ball, path=(), trail_color="#7dd3fc", grid=False):
    screen.fill("#101827")
    if grid:
        for x in range(0, WIDTH, GRID_STEP):
            pygame.draw.line(screen, "#1c2a40", (x, 0), (x, HEIGHT))
        for y in range(0, HEIGHT, GRID_STEP):
            pygame.draw.line(screen, "#1c2a40", (0, y), (WIDTH, y))
    if level.walls is None:
        wall = pygame.Rect(0, 0, WALL_WIDTH, level.wall_height)
        wall.midbottom = (level.wall_x, HEIGHT)
        pygame.draw.rect(screen, "#64748b", wall)
    else:
        for item in level.walls:
            a, b = screen_point(item.start), screen_point(item.end)
            color = WALL_COLORS[item.surface]
            pygame.draw.line(screen, color, a, b, item.width)
            for point in (a, b):
                pygame.draw.circle(screen, color, point, item.width // 2)
            if item.surface == "belt":
                draw_belt(screen, a, b)
            elif item.surface == "reverse belt":
                draw_belt(screen, b, a)
            if item.surface == "spring":
                x, y = a
                for offset in (10, 30, 50):
                    cx = x + offset
                    pygame.draw.lines(screen, "white", False, [(cx-5, y+3), (cx, y-3), (cx+5, y+3)], 2)
    pygame.draw.line(screen, "#94a3b8", (0, HEIGHT), (WIDTH, HEIGHT), 3)

    target = screen_point(level.target)
    pygame.draw.circle(screen, "#4ade80", target, level.target_radius, 4)

    if platform is not None:
        start, end = map(screen_point, platform.endpoints())
        color = "#fbbf24"
        pygame.draw.line(screen, color, start, end, PLATFORM_RADIUS * 2)
        for point in (start, end):
            pygame.draw.circle(screen, color, point, PLATFORM_RADIUS)
    draw_trail(screen, path, trail_color)
    pygame.draw.circle(screen, "#fb5267", screen_point(ball), BALL_RADIUS)


PANEL_SIZE = (560, 420)
MATCH_SIZE = (PANEL_SIZE[0] * 2, PANEL_SIZE[1] + 88)


def draw_match(screen, font, match, level, platform, replay, elapsed, message):
    screen.fill("#0b1220")
    player_path = model_path = [level.ball]
    opponent = None
    if replay is not None:
        player_path, model_path = replay.paths(elapsed)
        platform = replay.player_move
        opponent = replay.model_move

    panel = pygame.Surface((WIDTH, HEIGHT))
    sides = [
        ("You", match.player_score, platform, player_path, "#7dd3fc"),
        ("Model", match.model_score, opponent, model_path, "#c4b5fd"),
    ]
    for index, (name, score, move, path, color) in enumerate(sides):
        x = index * PANEL_SIZE[0]
        draw_scene(panel, level, move, path[-1], path, color)
        screen.blit(pygame.transform.smoothscale(panel, PANEL_SIZE), (x, 40))
        title = font.render(f"{name}   {score}", True, color)
        screen.blit(title, (x + 16, 12))

    middle = PANEL_SIZE[0]
    pygame.draw.line(screen, "#475569", (middle, 40), (middle, 40 + PANEL_SIZE[1]))
    caption = f"Round {match.current}/{match.rounds}     {message}"
    screen.blit(font.render(caption, True, "#e2e8f0"), (16, MATCH_SIZE[1] - 32))


def adjust_platform(event, level, platform, dragging, in_match=False):
    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        dragging = True
    if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
        dragging = False

    candidate = platform
    if dragging and event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION):
        x, y = event.pos
        if in_match:
            width, height = PANEL_SIZE
            if not (0 <= x < width and 40 <= y < 40 + height):
                return platform, False
            x = round(x * WIDTH / width)
            y = round((y - 40) * HEIGHT / height)
        candidate = Platform(x, HEIGHT - y, platform.angle)
    if event.type == pygame.MOUSEWHEEL:
        angle = max(-60, min(60, platform.angle + event.y))
        candidate = Platform(platform.x, platform.y, angle)
    if can_place(level, candidate):
        platform = candidate
    return platform, dragging


def run_match(model, font, clock):
    screen = pygame.display.set_mode(MATCH_SIZE)
    match = Match()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder = Path(__file__).parent / "replays" / stamp
    levels = match_levels(match.rounds)
    level = levels[0]
    platform = Platform(level.ball[0], 160, -15)
    dragging = False
    replay = None
    elapsed = 0

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return True
                if replay is not None and not replay.complete(elapsed):
                    continue
                if event.key == pygame.K_n and match.next_round():
                    level = levels[match.current - 1]
                    platform = Platform(level.ball[0], 160, -15)
                    dragging = False
                    replay = None
                if event.key == pygame.K_r:
                    replay = None
                if event.key == pygame.K_SPACE and replay is None:
                    dragging = False
                    replay = play_round(level, platform, model)
                    start = pygame.time.get_ticks()
                    elapsed = 0

            if replay is None:
                platform, dragging = adjust_platform(event, level, platform, dragging, True)

        message = f"Drag    Wheel ({platform.angle} deg)    Space to start"
        if match.scored:
            message = "Practice    " + message
        if replay is not None:
            elapsed = (pygame.time.get_ticks() - start) / 1000
            message = "Playing"
            if replay.complete(elapsed):
                if not match.scored:
                    filename = folder / f"round-{match.current:02}.json"
                    try:
                        save_round(filename, level, replay, match)
                    except OSError as error:
                        print(f"Could not save replay: {error}")
                    match.record(replay.player.hit, replay.model.hit)
                player = "Hit" if replay.player.hit else "Miss"
                opponent = "Hit" if replay.model.hit else "Miss"
                message = f"You: {player}    Model: {opponent}    R to practice"
                if not match.finished():
                    message += "    N for next round"

        if match.finished():
            outcome = "Draw"
            if match.player_score > match.model_score:
                outcome = "You win"
            if match.player_score < match.model_score:
                outcome = "Model wins"
            message = f"Final: {outcome}    {message}"
        message += "    Esc to exit"
        draw_match(screen, font, match, level, platform, replay, elapsed, message)
        pygame.display.flip()
        clock.tick(60)


def draw_map(screen, scores, hits):
    for move, score in scores.items():
        point = screen_point((move.x, move.y))
        color = (35, 55 + int(190 * score), 105 + int(130 * score))
        pygame.draw.circle(screen, color, point, 6)
        if move in hits:
            pygame.draw.circle(screen, "#4ade80", point, 9, 2)


def level_thumbnail(path):
    try:
        level, board = load_level(path)
    except (OSError, ValueError):
        return None
    scene = pygame.Surface((WIDTH, HEIGHT))
    draw_scene(scene, level, board, level.ball)
    return pygame.transform.smoothscale(scene, (352, 264))


def draw_library(screen, font, paths, index, thumbnail):
    pygame.draw.rect(screen, "#1c2a40", (26, 82, 748, 436), border_radius=8)
    title = f"Saved levels    {index + 1} / {len(paths)}"
    screen.blit(font.render(title, True, "#7dd3fc"), (50, 100))
    start = index // 10 * 10
    for row, path in enumerate(paths[start:start + 10]):
        y = 144 + row * 35
        if start + row == index:
            pygame.draw.rect(screen, "#334e70", (40, y - 5, 350, 30))
        label = font.render(path.stem.split("__", 1)[-1][:40], True, "#e2e8f0")
        screen.blit(label, (50, y), (0, 0, 330, 30))
    if thumbnail is None:
        screen.blit(font.render("Preview unavailable", True, "#e2e8f0"), (494, 284))
    else:
        screen.blit(thumbnail, (404, 144))


def draw_editor_help(screen, font):
    lines = [
        "Editor controls",
        "Drag empty space to draw a wall",
        "Drag an end to resize or rotate a wall",
        "Wheel    Change wall width or spring height",
        "Middle click    Cycle materials and conveyor directions",
        "Right click / Delete    Remove wall or spring",
        "B    Place a spring at the cursor",
        "G    Grid snapping      Ctrl+N    Empty level",
        "Ctrl+D    Copy wall or spring under cursor",
        "Ctrl+Z    Undo last change",
        "S    Save    Ctrl+S    Name draft    L    Next    F2    Library",
        "E    Leave editor      Space    Shoot in play mode",
        "F1 / Esc    Close help",
    ]
    pygame.draw.rect(screen, "#1c2a40", (132, 82, 536, 436), border_radius=8)
    for i, line in enumerate(lines):
        color = "#7dd3fc" if i == 0 else "#e2e8f0"
        screen.blit(font.render(line, True, color), (156, 100 + i * 32))


def draw_status(screen, font, message):
    limit = WIDTH - 32
    lines = [message]
    if font.size(message)[0] > limit:
        split = 1
        while split < len(message) and font.size(message[:split + 1])[0] <= limit:
            split += 1
        space = message.rfind(" ", 0, split + 1)
        if space > 0 and font.size(message[space:].strip())[0] <= limit:
            split = space
        rest = message[split:].strip()
        if font.size(rest)[0] > limit:
            rest = rest[:split * 2]
            while font.size(rest + "...")[0] > limit:
                rest = rest[:-1]
            rest += "..."
        lines = [message[:split].strip(), rest]
    y = HEIGHT + (48 - len(lines) * 22) // 2
    for line in lines:
        label = font.render(line, True, "#e2e8f0")
        screen.blit(label, (16, y))
        y += 22


def shot_report(name, level, move, result):
    closest = min(dist(point, level.target) for point in result.trajectory)
    limit = level.target_radius - BALL_RADIUS
    position = f"X {move.x:.0f} Y {move.y:.0f}   {move.angle:.1f} deg"
    outcome = "Hit" if result.hit else "Miss"
    if result.spring_launches:
        outcome += f"   Spring x{result.spring_launches}"
    for wall in level.segments():
        if wall.start[1] == wall.end[1] or wall.start[0] == wall.end[0]:
            continue
        if follows_slope(result.trajectory, wall):
            outcome += "   Along slope"
            break
    return f"{name}   {position}   {outcome}   Center {closest:.1f}px   Limit {limit:.1f}px"


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT + 48))
    pygame.display.set_caption("PhysicsMind")
    clock = pygame.time.Clock()
    number = 1
    combo_number = 0
    varied_number = 0
    level_title = "Level 1"
    level = Level()
    platform = Platform(150, 160, -15)

    font = pygame.font.Font(None, 24)
    dragging = False
    result = None
    weights = Path(__file__).with_name("model.pt")
    has_weights = weights.is_file()
    rough_path = weights.with_name("rough_policy.pt")
    varied_path = weights.with_name("varied_policy.pt")
    networks = {
        weights.with_name("shot_policy.pt"): "CNN Base",
        weights.with_name("mixed_policy.pt"): "CNN Mixed",
        weights.with_name("validated_policy.pt"): "CNN Validated",
        weights.with_name("mechanics_policy.pt"): "CNN Mechanics",
        weights.with_name("balanced_policy.pt"): "CNN Balanced",
        weights.with_name("combo_policy.pt"): "CNN Combo",
        varied_path: "CNN Varied",
        rough_path: "Rough auto",
    }

    def available_networks():
        return [path for path in networks if path.is_file()
                and (path != rough_path or varied_path.is_file())]

    available = available_networks()
    policy_path = available[0] if available else next(iter(networks))
    policy_name = networks[policy_path]
    policy = None
    shot_name = "Model"
    report = None
    history = []
    folder = Path(__file__).parent / "custom_levels"
    last_file = None
    draft_name = None
    editing = False
    library = []
    show_help = False
    grid = False
    edited = False
    warning = None
    preview = False
    save_status = None
    selected = None
    scores = None
    hits = set()
    model = None
    model_move = None
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN, pygame.MOUSEWHEEL):
                warning = None
            if draft_name is not None:
                if event.type == pygame.TEXTINPUT:
                    allowed = (c for c in event.text if c.isalnum() or c in " -_")
                    draft_name = (draft_name + "".join(allowed))[:24]
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        draft_name = None
                    elif event.key == pygame.K_BACKSPACE:
                        draft_name = draft_name[:-1]
                    elif event.key == pygame.K_RETURN and draft_name.strip():
                        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                        path = folder / f"{stamp}__{draft_name.strip()}.json"
                        try:
                            save_level(path, level, platform, draft=True)
                            last_file = None
                            draft_name = None
                            warning = "Draft saved"
                        except OSError:
                            warning = "Save failed. Enter to retry or Esc to cancel"
                if draft_name is None:
                    pygame.key.stop_text_input()
                continue
            if library:
                step = 0
                open_file = False
                if event.type == pygame.MOUSEWHEEL:
                    step = -event.y
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    x, y = event.pos
                    row, offset = divmod(y - 139, 35)
                    choice = index // 10 * 10 + row
                    if 40 <= x < 390 and 0 <= row < 10 and offset < 30 and choice < len(library):
                        step = choice - index
                        open_file = event.dict.get("clicks", 1) >= 2
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_F2):
                        library = []
                        continue
                    if event.key in (pygame.K_UP, pygame.K_DOWN):
                        step = 1 if event.key == pygame.K_DOWN else -1
                    open_file = event.key == pygame.K_RETURN
                if step:
                    index = (index + step) % len(library)
                    thumbnail = level_thumbnail(library[index])
                if open_file:
                    try:
                        loaded, board = load_level(library[index])
                    except (OSError, ValueError):
                        warning = "Cannot open this file. Select another level."
                        continue
                    if (level, platform) != (loaded, board):
                        history.append((level, platform, edited))
                        level, platform, edited = loaded, board, True
                    last_file = library[index]
                    library = []
                    warning = f"Loaded {last_file.stem}"
                continue
            if editing and event.type == pygame.KEYDOWN and event.key == pygame.K_F1:
                show_help = not show_help
                selected = None
                continue
            if show_help:
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    show_help = False
                continue
            if event.type == pygame.KEYDOWN and event.key == pygame.K_e:
                editing = not editing
                selected = None
                dragging = False
                scores = result = model_move = None
                continue

            if editing and event.type == pygame.KEYDOWN:
                ctrl = getattr(event, "mod", 0) & pygame.KMOD_CTRL
                x, y = pygame.mouse.get_pos()
                point = x, HEIGHT - y
                if event.key == pygame.K_F2:
                    selected = None
                    library = sorted(folder.glob("*.json"), reverse=True)
                    if not library:
                        warning = "No saved levels"
                    index = library.index(last_file) if last_file in library else 0
                    if library:
                        thumbnail = level_thumbnail(library[index])
                    continue
                if ctrl and event.key == pygame.K_n:
                    history.append((level, platform, edited))
                    level = Level(walls=())
                    platform = Platform(level.ball[0], 160, -15)
                    edited = True
                    selected = None
                    warning = "Empty level. Ctrl+Z to undo"
                    continue
                if ctrl and event.key == pygame.K_s:
                    selected = None
                    pygame.key.start_text_input()
                    draft_name = ""
                    continue
                if event.key == pygame.K_g:
                    grid = not grid
                    selected = None
                    continue
                if event.key == pygame.K_s:
                    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                    try:
                        save_level(folder / f"{stamp}.json", level, platform, draft=True)
                        last_file = None
                        warning = "Draft saved"
                    except OSError:
                        warning = "Save failed. Press S to retry"
                    continue
                if event.key == pygame.K_l:
                    selected = None
                    try:
                        paths = sorted(folder.glob("*.json"), reverse=True)
                        if not paths:
                            warning = "No saved levels"
                            continue
                        index = 0
                        if last_file in paths:
                            index = (paths.index(last_file) + 1) % len(paths)
                        last_file = paths[index]
                        loaded, board = load_level(last_file)
                    except (OSError, ValueError):
                        warning = "Cannot load file. Press L for next"
                        continue
                    if (level, platform) != (loaded, board):
                        history.append((level, platform, edited))
                        level, platform, edited = loaded, board, True
                    warning = f"Loaded {index + 1}/{len(paths)}   {last_file.stem}   L next"
                    continue
                if ctrl and event.key == pygame.K_z:
                    if history:
                        level, platform, edited = history.pop()
                    else:
                        warning = "Nothing to undo"
                    selected = None
                    continue
                if ctrl and event.key == pygame.K_d:
                    candidate = duplicate_wall(level, point)
                elif event.key == pygame.K_DELETE:
                    candidate = edit_wall(level, wall_drag(level, point), point, "delete")
                elif event.key == pygame.K_b:
                    candidate = add_spring(level, snap(point) if grid else point)
                else:
                    continue
            elif editing and event.type == pygame.MOUSEWHEEL:
                x, y = pygame.mouse.get_pos()
                point = x, HEIGHT - y
                candidate = adjust_wall(level, point, event.y)
                if candidate != level:
                    i, _, _ = wall_drag(level, point)
                    item = candidate.walls[i]
                    if item.surface == "spring":
                        warning = f"Spring height: {item.spring_height} px"
                    else:
                        warning = f"Wall width: {item.width} px"
            elif editing and event.type == pygame.MOUSEBUTTONDOWN and event.button in (2, 3):
                x, y = event.pos
                point = x, HEIGHT - y
                action = "delete" if event.button == 3 else "surface"
                drag = wall_drag(level, point)
                candidate = edit_wall(level, drag, point, action)
                if action == "surface" and candidate != level:
                    warning = "Surface: " + candidate.walls[drag[0]].surface
            else:
                candidate = None
            if candidate is not None:
                board = fit_platform(candidate, platform)
                if board and candidate != level:
                    history.append((level, platform, edited))
                    level, platform = candidate, board
                    edited = True
                else:
                    warning = "Check cursor position and space"
                selected = None
                continue
            if result is None and event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                x, y = event.pos
                obj = pick_object(level, (x, HEIGHT - y))
                if editing or obj == "ball":
                    drag_saved = False
                    selected = obj
                    if editing and obj not in ("ball", "target"):
                        original = level
                        selected = wall_drag(level, (x, HEIGHT - y))
                    dragging = False
                    continue
            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                selected = None
            if selected and event.type == pygame.MOUSEMOTION:
                x, y = event.pos
                point = x, HEIGHT - y
                if isinstance(selected, tuple):
                    drag = selected
                    if grid:
                        drag, point = grid_drag(original, selected, point)
                    candidate = edit_wall(original, drag, point)
                else:
                    if editing and grid:
                        point = snap(point)
                    candidate = move_object(level, selected, point)
                board = fit_platform(candidate, platform)
                if board and level != candidate:
                    if not drag_saved:
                        history.append((level, platform, edited))
                        drag_saved = True
                    level = candidate
                    warning = None
                    platform = board
                    edited = True
                    if scores is not None:
                        moves = grid_moves(level, platform.angle)
                        scores = predict_map(model, level, moves)
                        hits = set()
                continue
            if editing:
                continue

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_TAB:
                    if result is not None:
                        warning = "Press R before switching networks"
                        continue
                    available = available_networks()
                    if not available or available == [policy_path]:
                        warning = "No other network available"
                        continue
                    index = available.index(policy_path) if policy_path in available else -1
                    policy_path = available[(index + 1) % len(available)]
                    policy_name = networks[policy_path]
                    policy = None
                    warning = f"{policy_name} selected. Press A to shoot."
                    continue
                custom = level.walls is not None
                if custom and event.key in (pygame.K_h, pygame.K_p):
                    warning = "Map and path require a standard level. Press A for CNN."
                    continue
                direct = event.key == pygame.K_a or (custom and event.key == pygame.K_m)
                if direct and result is None:
                    if not policy_path.is_file():
                        warning = f"Missing {policy_path.name}. Run train_policy.py first."
                        continue
                    if policy_path == rough_path and not varied_path.is_file():
                        warning = "Rough auto requires varied_policy.pt. Tab to switch."
                        continue
                    from policy import load_policy, load_rough_policy, propose_move
                    if policy is None:
                        from pickle import UnpicklingError
                        try:
                            if policy_path == rough_path:
                                policy = load_rough_policy(rough_path, varied_path)
                            else:
                                policy = load_policy(policy_path)
                        except (OSError, RuntimeError, EOFError, UnpicklingError, ValueError, TypeError, IndexError, KeyError):
                            warning = f"Cannot load {policy_path.name}. Try manual play."
                            continue
                    model_move, reason = propose_move(policy, level, explain=True)
                    shot_name = policy_name
                    if policy_path == rough_path:
                        from rough_policy import rough_features
                        shot_name = "Rough" if rough_features(level) is not None else "CNN Varied"
                    if model_move is not None and reason:
                        shot_name += f' ({reason})'
                    if model_move is None:
                        warning = f"{shot_name}: {reason}. Space for manual play."
                        continue
                if event.key == pygame.K_p:
                    preview = not preview
                if event.key == pygame.K_s and result and result.hit and model_move is None:
                    duration = (len(result.trajectory) - 1) * TIME_STEP
                    if (pygame.time.get_ticks() - start) / 1000 >= duration and save_status != "Saved":
                        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                        path = folder / f"{stamp}.json"
                        try:
                            save_level(path, level, platform)
                            last_file = None
                            save_status = "Saved"
                        except OSError:
                            save_status = "Save failed, press S to retry"
                if event.key in (pygame.K_n, pygame.K_j):
                    if event.key == pygame.K_j:
                        if getattr(event, "mod", 0) & pygame.KMOD_SHIFT:
                            surfaces = ("soft", "ice", "rough")
                            material = surfaces[varied_number % len(surfaces)]
                            seed = 4400000 + varied_number
                            varied_number += 1
                            next_title = f"{material.title()} slope {varied_number}"
                            shortcut = "Shift+J"
                        else:
                            material = None
                            seed = 3400000 + combo_number
                            combo_number += 1
                            next_title = f"Combo {combo_number}"
                            shortcut = "J"
                        try:
                            level = mechanism_level(seed, "combo", material)
                        except RuntimeError:
                            warning = f"Cannot generate combo. Press {shortcut} to try another."
                            continue
                        level_title = next_title
                    else:
                        number += 1
                        level = generate_level(number)
                        level_title = f"Level {number}"
                    scores = None
                    edited = False
                    selected = None
                    history.clear()
                    platform = Platform(level.ball[0], 160, -15)
                    dragging = False
                    result = None
                    model_move = None
                if event.key == pygame.K_r:
                    result = None
                    model_move = None
                if not direct and event.key in (pygame.K_m, pygame.K_v, pygame.K_h) and result is None and has_weights:
                    from model import choose_move, choose_edited_move, load_model

                    if model is None:
                        model = load_model(weights)
                    if event.key == pygame.K_h:
                        from heatmap import grid_moves, predict_map, check_map

                        hits = set()
                        if scores is None:
                            moves = grid_moves(level, platform.angle)
                            scores = predict_map(model, level, moves)
                        else:
                            scores = None
                        continue
                    if event.key == pygame.K_v:
                        dragging = False
                        running = run_match(model, font, clock)
                        screen = pygame.display.set_mode((WIDTH, HEIGHT + 48))
                        break
                    shot_name = "Model"
                    if edited:
                        if level.wall_height + BALL_RADIUS > level.ball[1]:
                            warning = "Wall too high. Raise the ball or lower the wall."
                            continue
                        model_move = choose_edited_move(model, level, platform)
                        if model_move is None:
                            warning = "Model found no shot. Try moving the ball."
                            continue
                    else:
                        model_move = choose_move(model, level)

                if result is None and (event.key == pygame.K_SPACE or model_move):
                    dragging = False
                    selected = None
                    save_status = None
                    result = simulate(level, model_move or platform, record=True)
                    report = None
                    if direct:
                        report = shot_report(shot_name, level, model_move, result)
                        if not result.hit:
                            warning = report + "   Space manual"
                            result = model_move = report = None
                            continue
                    if edited and model_move is not None and not result.hit:
                        result = model_move = None
                        warning = f"{shot_name} missed. Try manual play."
                        continue
                    start = pygame.time.get_ticks()

            if result is not None:
                continue

            old_angle = platform.angle
            platform, dragging = adjust_platform(event, level, platform, dragging)
            if scores is not None:
                if event.type == pygame.KEYDOWN and event.key == pygame.K_c:
                    hits = set(check_map(level, scores))
                if platform.angle != old_angle:
                    moves = grid_moves(level, platform.angle)
                    scores = predict_map(model, level, moves)
                    hits = set()

        path = ()
        ball = level.ball
        message = f"Drag    Wheel ({platform.angle}°)    Space shoot"
        if available:
            message += f"   A {policy_name}"
            if len(available) > 1:
                message += "   Tab switch"
        if has_weights and level.walls is None:
            message += "    M model    V match    H map"
        if result is not None:
            elapsed = (pygame.time.get_ticks() - start) / 1000
            last = len(result.trajectory) - 1
            frame = min(int(elapsed / TIME_STEP), last)
            path = result.trajectory[:frame + 1]
            ball = path[-1]
            message = "R to reset"
            if frame == last:
                outcome = "Hit!" if result.hit else "Miss"
                message = f"{outcome}    R to try again"
                if result.hit and model_move is None:
                    message += "    " + (save_status or "S to save level")

        if model_move is not None:
            message = f"{shot_name} ({model_move.angle:.1f} deg)    {message}"
        move = None if editing else model_move or platform
        draw_scene(screen, level, move, ball, path, grid=editing and grid)
        if scores is not None and result is None:
            draw_map(screen, scores, hits)
            message = f"Drag    Wheel ({platform.angle}°)    C check    Space shoot    H close"
        if preview and move is not None and level.walls is None:
            draw_prediction(screen, predict_path(level, move))
            draw_trail(screen, path, "#7dd3fc")
            pygame.draw.circle(screen, "#fb5267", screen_point(ball), BALL_RADIUS)
        if result is None and level.walls is None:
            message += "    P hide" if preview else "    P path"
        if warning:
            message = warning
        elif model_move is not None and report and frame == last:
            message = report + "   R reset"
        else:
            title = "Custom level" if edited else level_title
            message = f"{title}    {message}    N next   J combo   Shift+J slopes   E edit"
        if editing:
            for item in level.segments():
                for point in (item.start, item.end):
                    pygame.draw.circle(screen, "#e2e8f0", screen_point(point), 5)
            message = warning or "F1 help   F2 library   Drag walls   B spring   G grid   S save   L load   E play"
            if draft_name is not None:
                message = warning or f"Name: {draft_name}_    Enter save    Esc cancel"
            if library:
                draw_library(screen, font, library, index, thumbnail)
                message = warning or "Click / Wheel / Arrows select    Double-click / Enter load    Esc cancel"
            if show_help:
                draw_editor_help(screen, font)
                message = "F1 or Esc to close help"
        draw_status(screen, font, message)
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
