import json
from unittest.mock import Mock

import pygame
import pytest
import torch

import game
from model import choose_move, create_model
from physics import Level, Platform


@pytest.mark.parametrize("with_weights", [True, False])
def test_model_controls(monkeypatch, tmp_path, with_weights):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    player = Platform(150, 160, -9)
    expected = player
    if with_weights:
        model = create_model()
        torch.save(model.state_dict(), tmp_path / "model.pt")
        expected = choose_move(model, Level())

    event = pygame.event.Event
    frames = [
        [event(pygame.MOUSEWHEEL, y=6)],
        [event(pygame.KEYDOWN, key=pygame.K_m)],
        [event(pygame.KEYDOWN, key=pygame.K_SPACE)],
        [event(pygame.KEYDOWN, key=pygame.K_r), event(pygame.QUIT)],
    ]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    draw = Mock(wraps=game.draw_scene)
    monkeypatch.setattr(game, "draw_scene", draw)
    game.main()

    before, model_frame, shot, reset = draw.call_args_list
    assert before.args[2] == player
    assert model_frame.args[2] == expected
    assert bool(model_frame.args[4]) == with_weights
    assert shot.args[2] == expected
    assert shot.args[4]
    assert reset.args[2] == player
    assert not reset.args[4]


def test_match_drag():
    level = Level()
    platform = Platform(150, 160, -15)
    click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(140, 320))
    moved, dragging = game.adjust_platform(click, level, platform, False, True)
    assert moved == Platform(200, 200, -15)
    assert dragging

    motion = pygame.event.Event(pygame.MOUSEMOTION, pos=(700, 320))
    result, dragging = game.adjust_platform(motion, level, moved, dragging, True)
    assert result == moved
    assert not dragging


def test_full_match(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    torch.save(create_model().state_dict(), tmp_path / "model.pt")
    monkeypatch.setattr(game, "match_levels", lambda count: [Level()] * count)

    def key(code):
        return [pygame.event.Event(pygame.KEYDOWN, key=code)]

    frames = [key(pygame.K_v), key(pygame.K_n)]
    frames.append([pygame.event.Event(pygame.MOUSEWHEEL, y=4)])
    frames.extend([key(pygame.K_SPACE), [], key(pygame.K_r)])
    frames.extend([key(pygame.K_SPACE), [], key(pygame.K_n)])
    for _ in range(9):
        frames.extend([key(pygame.K_SPACE), [], key(pygame.K_n)])
    frames.extend([key(pygame.K_ESCAPE), [pygame.event.Event(pygame.QUIT)]])

    ticks = [0, 0, 5100] * 11 + [5200]
    monkeypatch.setattr(pygame.time, "get_ticks", Mock(side_effect=ticks))
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    snapshots = []

    def capture(screen, font, match, level, platform, replay, elapsed, message):
        snapshots.append((match.current, match.player_score, message))
        draw(screen, font, match, level, platform, replay, elapsed, message)

    draw = game.draw_match
    monkeypatch.setattr(game, "draw_match", capture)
    solo = Mock(wraps=game.draw_scene)
    monkeypatch.setattr(game, "draw_scene", solo)
    game.main()

    assert snapshots[0][:2] == (1, 0)
    assert snapshots[2][:2] == (1, 0)
    assert snapshots[3][:2] == (1, 1)
    assert "Practice" in snapshots[4][2]
    assert snapshots[7][:2] == (2, 1)
    assert snapshots[-1][0] == 10
    assert "Final" in snapshots[-1][2]
    assert solo.call_args.args[2] == Platform(150, 160, -15)

    files = sorted((tmp_path / "replays").glob("*/round-*.json"))
    assert len(files) == 10
    for number, path in enumerate(files, start=1):
        data = json.loads(path.read_text())
        assert data["match"]["current"] == number
        assert not data["match"]["scored"]
        assert path.name == f"round-{number:02}.json"
    assert json.loads(files[0].read_text())["match"]["player_score"] == 0
    assert json.loads(files[1].read_text())["match"]["player_score"] == 1


def test_editor_shortcuts(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (250, 300))
    event = pygame.event.Event
    def key(code):
        return event(pygame.KEYDOWN, key=code, mod=pygame.KMOD_CTRL)

    frames = [
        [key(pygame.K_e), key(pygame.K_b)],
        [key(pygame.K_d)],
        [key(pygame.K_DELETE)],
        [key(pygame.K_z)],
        [event(pygame.MOUSEBUTTONDOWN, button=1, pos=(250, 300)),
         event(pygame.MOUSEMOTION, pos=(310, 340)),
         event(pygame.MOUSEMOTION, pos=(350, 370))],
        [key(pygame.K_z), event(pygame.QUIT)],
    ]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    draw = Mock(wraps=game.draw_scene)
    monkeypatch.setattr(game, "draw_scene", draw)
    game.main()
    walls = [call.args[1].walls for call in draw.call_args_list]
    assert [len(row) for row in walls] == [2, 3, 2, 3, 3, 3]
    assert walls[1][-1].surface == "spring"
    assert walls[4] != walls[3]
    assert walls[5] == walls[3] == walls[1]


def test_draft_controls(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (250, 300))
    event = pygame.event.Event

    def key(code, mod=0):
        return event(pygame.KEYDOWN, key=code, mod=mod)

    frames = [
        [key(pygame.K_e), key(pygame.K_l), key(pygame.K_s)],
        [key(pygame.K_b), key(pygame.K_s)],
        [key(pygame.K_DELETE), key(pygame.K_l)],
        [key(pygame.K_l)],
        [key(pygame.K_z, pygame.KMOD_CTRL), event(pygame.QUIT)],
    ]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    draw = Mock(wraps=game.draw_scene)
    monkeypatch.setattr(game, "draw_scene", draw)
    game.main()
    levels = [call.args[1] for call in draw.call_args_list]
    assert len(list((tmp_path / "custom_levels").glob("*.json"))) == 2
    assert levels[1].walls[-1].surface == "spring"
    assert levels[0] == levels[3] == Level()
    assert levels[1] == levels[2] == levels[4]


def test_grid_controls(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (253, 303))
    event = pygame.event.Event

    def drag(start, end):
        return [event(pygame.MOUSEBUTTONDOWN, button=1, pos=start),
                event(pygame.MOUSEMOTION, pos=end),
                event(pygame.MOUSEBUTTONUP, button=1, pos=end)]

    frames = [
        [event(pygame.KEYDOWN, key=pygame.K_e)],
        [event(pygame.KEYDOWN, key=pygame.K_g), event(pygame.KEYDOWN, key=pygame.K_b)],
        drag((173, 202), (323, 224)),
        drag((237, 208), (280, 225)),
        drag((150, 80), (132, 112)),
        [event(pygame.KEYDOWN, key=pygame.K_g), event(pygame.QUIT)],
    ]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    draw = Mock(wraps=game.draw_scene)
    monkeypatch.setattr(game, "draw_scene", draw)
    game.main()
    calls = draw.call_args_list
    assert [c.kwargs["grid"] for c in calls] == [False, True, True, True, True, False]
    level = calls[-1].args[1]
    assert level.walls[1].start == (230, 300)
    assert level.walls[2].start == (220, 380)
    assert level.walls[2].end == (360, 360)
    assert level.ball == (140, 480)


def test_help_and_broken_draft(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    folder = tmp_path / "custom_levels"
    saved = game.add_spring(Level(), (200, 300))
    game.save_level(folder / "1.json", saved, Platform(150, 160, -15), draft=True)
    (folder / "2.json").write_text("{")
    event = pygame.event.Event

    def key(code):
        return event(pygame.KEYDOWN, key=code)

    frames = [
        [key(pygame.K_e), key(pygame.K_F1), key(pygame.K_l)],
        [key(pygame.K_ESCAPE), key(pygame.K_l)],
        [key(pygame.K_l), event(pygame.QUIT)],
    ]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    draw = Mock(wraps=game.draw_scene)
    help_panel = Mock(wraps=game.draw_editor_help)
    monkeypatch.setattr(game, "draw_scene", draw)
    monkeypatch.setattr(game, "draw_editor_help", help_panel)
    game.main()
    help_panel.assert_called_once()
    assert [c.args[1] for c in draw.call_args_list] == [Level(), Level(), saved]


def test_level_library(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    folder = tmp_path / "custom_levels"
    saved = game.add_spring(Level(), (200, 300))
    game.save_level(folder / "1.json", saved, Platform(150, 160, -15), draft=True)
    (folder / "2.json").write_text("{")

    def key(code):
        return pygame.event.Event(pygame.KEYDOWN, key=code)

    frames = [
        [key(pygame.K_e), key(pygame.K_F2), key(pygame.K_RETURN)],
        [key(pygame.K_DOWN), key(pygame.K_ESCAPE)],
        [key(pygame.K_F2), key(pygame.K_UP), key(pygame.K_RETURN)],
        [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_z, mod=pygame.KMOD_CTRL),
         pygame.event.Event(pygame.QUIT)],
    ]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    draw = Mock(wraps=game.draw_scene)
    monkeypatch.setattr(game, "draw_scene", draw)
    game.main()
    assert [c.args[1] for c in draw.call_args_list if c.args[2] is None] == [Level(), Level(), saved, Level()]


def test_library_mouse(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    folder = tmp_path / "custom_levels"
    saved = game.add_spring(Level(), (200, 300))
    game.save_level(folder / "1.json", saved, Platform(150, 160, -15), draft=True)
    (folder / "2.json").write_text("{")
    event = pygame.event.Event
    frames = [
        [event(pygame.KEYDOWN, key=pygame.K_e), event(pygame.KEYDOWN, key=pygame.K_F2)],
        [event(pygame.MOUSEWHEEL, y=-1)], [],
        [event(pygame.MOUSEBUTTONDOWN, button=1, pos=(70, 145))],
        [event(pygame.MOUSEBUTTONDOWN, button=1, pos=(70, 180), clicks=2), event(pygame.QUIT)],
    ]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    panel = Mock(wraps=game.draw_library)
    draw = Mock(wraps=game.draw_scene)
    monkeypatch.setattr(game, "draw_library", panel)
    monkeypatch.setattr(game, "draw_scene", draw)
    game.main()
    previews = [c.args[-1] for c in panel.call_args_list]
    assert previews[0] is previews[3] is None
    assert previews[1] is previews[2] and previews[1].get_size() == (352, 264)
    assert draw.call_args.args[1] == saved


def test_named_empty_level(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    event = pygame.event.Event

    def ctrl(code):
        return event(pygame.KEYDOWN, key=code, mod=pygame.KMOD_CTRL)

    save = [ctrl(pygame.K_s), event(pygame.TEXTINPUT, text="../Ramp: 1"),
            event(pygame.KEYDOWN, key=pygame.K_RETURN)]
    frames = [
        [event(pygame.KEYDOWN, key=pygame.K_e), ctrl(pygame.K_n)],
        save, save,
        [ctrl(pygame.K_z)],
        [event(pygame.KEYDOWN, key=pygame.K_F2)],
        [event(pygame.KEYDOWN, key=pygame.K_RETURN), event(pygame.QUIT)],
    ]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    draw = Mock(wraps=game.draw_scene)
    monkeypatch.setattr(game, "draw_scene", draw)
    game.main()
    paths = list((tmp_path / "custom_levels").glob("*__Ramp 1.json"))
    assert len(paths) == 2
    assert game.load_level(paths[0])[0].walls == ()
    assert draw.call_args_list[3].args[1] == Level()
    assert draw.call_args.args[1].walls == ()


@pytest.mark.parametrize("move", [None, Platform(150, 100, 0), Platform(150, 160, -11)])
def test_custom_policy(monkeypatch, tmp_path, move):
    import policy
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    torch.save(policy.create_policy().state_dict(), tmp_path / "shot_policy.pt")
    propose = Mock(return_value=(move, "Invalid placement"))
    monkeypatch.setattr(policy, "propose_move", propose)
    event = pygame.event.Event
    frames = [
        [event(pygame.KEYDOWN, key=pygame.K_e),
         event(pygame.KEYDOWN, key=pygame.K_n, mod=pygame.KMOD_CTRL),
         event(pygame.KEYDOWN, key=pygame.K_e)],
        [event(pygame.KEYDOWN, key=pygame.K_m)],
        [event(pygame.QUIT)],
    ]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    draw = Mock(wraps=game.draw_scene)
    monkeypatch.setattr(game, "draw_scene", draw)
    game.main()
    propose.assert_called_once()
    assert propose.call_args.args[1].walls == ()
    assert bool(draw.call_args.args[4]) == (move is not None and move.angle == -11)


def test_shot_report():
    from physics import Result
    level = Level(target=(500, 300))
    move = Platform(140, 180, -12.25)
    miss = Result(False, [(100, 100), (530, 340), (700, 300)])
    text = game.shot_report("CNN", level, move, miss)
    assert "X 140 Y 180" in text
    assert "Miss" in text
    assert "Center 50.0px" in text
    assert "Limit 20.0px" in text
    hit = Result(True, [(520, 300)])
    assert "Hit" in game.shot_report("CNN", level, move, hit)


def test_skipped_shot_allows_manual_play(monkeypatch, tmp_path):
    import policy
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    torch.save(policy.create_policy().state_dict(), tmp_path / "shot_policy.pt")
    monkeypatch.setattr(policy, "propose_move", Mock(return_value=(Platform(150, 100, 0), None)))
    event = pygame.event.Event
    frames = [[event(pygame.KEYDOWN, key=pygame.K_a)],
              [event(pygame.KEYDOWN, key=pygame.K_SPACE), event(pygame.QUIT)]]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    draw = Mock(wraps=game.draw_scene)
    monkeypatch.setattr(game, "draw_scene", draw)
    game.main()
    assert not draw.call_args_list[0].args[4]
    assert draw.call_args.args[4]
    assert draw.call_args.args[2].angle == -15


@pytest.mark.parametrize("mixed", [False, True])
def test_policy_selection(monkeypatch, tmp_path, mixed):
    import policy
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    base = tmp_path / "shot_policy.pt"
    other = tmp_path / "mixed_policy.pt"
    base.touch()
    if mixed:
        other.touch()
    load = Mock(side_effect=lambda path: path)
    propose = Mock(return_value=(None, "Invalid placement"))
    monkeypatch.setattr(policy, "load_policy", load)
    monkeypatch.setattr(policy, "propose_move", propose)
    event = pygame.event.Event
    keys = [pygame.K_a, pygame.K_TAB, pygame.K_a, pygame.K_TAB, pygame.K_a]
    frames = [[event(pygame.KEYDOWN, key=k)] for k in keys]
    frames.append([event(pygame.QUIT)])
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    game.main()
    paths = [call.args[0] for call in propose.call_args_list]
    assert paths == [base, other if mixed else base, base]
    assert load.call_count == (3 if mixed else 1)


@pytest.mark.parametrize("message", ["CNN Mixed   " + "W"*80, "W"*240, "Space shoot " * 11])
def test_status_fits(message):
    pygame.font.init()
    font = pygame.font.Font(None, 24)
    screen = Mock()
    game.draw_status(screen, font, message)
    assert screen.blit.call_count == 2
    for call in screen.blit.call_args_list:
        label, (x, y) = call.args
        assert x + label.get_width() <= game.WIDTH - 16
        assert game.HEIGHT <= y <= game.HEIGHT + 48 - label.get_height()


@pytest.mark.parametrize("broken", [True, False])
def test_invalid_weights_allow_manual_play(monkeypatch, tmp_path, broken):
    import policy
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    path = tmp_path / "shot_policy.pt"
    if broken:
        path.write_bytes(b"invalid")
    else:
        state = policy.create_policy().state_dict()
        state["0.weight"].fill_(float("nan"))
        torch.save(state, path)
    event = pygame.event.Event
    frames = [[event(pygame.KEYDOWN, key=pygame.K_a)],
              [event(pygame.KEYDOWN, key=pygame.K_SPACE), event(pygame.QUIT)]]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    draw = Mock(wraps=game.draw_scene)
    monkeypatch.setattr(game, "draw_scene", draw)
    game.main()
    assert not draw.call_args_list[0].args[4]
    assert draw.call_args.args[4]
    assert policy.decode_move(Level(), [0, float("nan"), 0]) is None


@pytest.mark.parametrize("names", [
    ["shot", "mixed", "validated"],
    ["shot", "validated"],
    ["validated"],
    ["shot", "mixed", "validated", "mechanics"],
    ["shot", "mechanics"],
    ["mechanics"],
    ["shot", "mixed", "validated", "mechanics", "balanced"],
    ["shot", "balanced"],
    ["balanced"],
    ["shot", "mixed", "validated", "mechanics", "balanced", "combo"],
    ["shot", "combo"],
    ["combo"],
    ["shot", "mixed", "validated", "mechanics", "balanced", "combo", "varied"],
    ["shot", "varied"],
    ["varied"],
])
def test_network_selection(monkeypatch, tmp_path, names):
    import policy
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    paths = [tmp_path / f"{name}_policy.pt" for name in names]
    for path in paths:
        path.touch()
    monkeypatch.setattr(policy, "load_policy", lambda path: path)
    propose = Mock(return_value=(None, "Invalid placement"))
    monkeypatch.setattr(policy, "propose_move", propose)
    event = pygame.event.Event
    keys = [pygame.K_a] + [pygame.K_TAB, pygame.K_a] * len(paths)
    frames = [[event(pygame.KEYDOWN, key=k)] for k in keys]
    frames.append([event(pygame.QUIT)])
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    status = Mock(wraps=game.draw_status)
    monkeypatch.setattr(game, "draw_status", status)
    game.main()
    assert [call.args[0] for call in propose.call_args_list] == paths + paths[:1]
    for name in ("validated", "mechanics", "balanced", "combo", "varied"):
        label = "CNN " + name.title()
        shown = any(label in call.args[2] for call in status.call_args_list)
        assert shown == (name in names)


@pytest.mark.parametrize("name", ["mechanics", "balanced", "combo", "varied"])
def test_single_prediction(monkeypatch, tmp_path, name):
    import policy
    from mechanics import mechanism_level

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    path = tmp_path / f"{name}_policy.pt"
    torch.save(policy.create_policy().state_dict(), path)
    if name == "varied":
        level = mechanism_level(505, "combo", "ice")
    else:
        level = mechanism_level(505, "combo" if name == "combo" else "spring")
    monkeypatch.setattr(game, "generate_level", lambda number: level)
    propose = Mock(wraps=policy.propose_move)
    monkeypatch.setattr(policy, "propose_move", propose)
    event = pygame.event.Event
    frames = [[event(pygame.KEYDOWN, key=pygame.K_n)],
              [event(pygame.KEYDOWN, key=pygame.K_a)], [], [event(pygame.QUIT)]]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    game.main()
    propose.assert_called_once()
    assert propose.call_args.args[1] == level


def test_switch_back_after_bad_weights(monkeypatch, tmp_path):
    import policy

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    base = tmp_path / "shot_policy.pt"
    torch.save(policy.create_policy().state_dict(), base)
    torch.save({}, tmp_path / "balanced_policy.pt")
    propose = Mock(return_value=(None, "Invalid placement"))
    monkeypatch.setattr(policy, "propose_move", propose)
    event = pygame.event.Event
    keys = [pygame.K_TAB, pygame.K_a, pygame.K_TAB, pygame.K_a]
    frames = [[event(pygame.KEYDOWN, key=k)] for k in keys]
    frames.append([event(pygame.QUIT)])
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    status = Mock(wraps=game.draw_status)
    monkeypatch.setattr(game, "draw_status", status)
    game.main()
    messages = [call.args[2] for call in status.call_args_list]
    assert any("Cannot load balanced_policy.pt" in text for text in messages)
    assert "CNN Base" in messages[-1]
    propose.assert_called_once()


def test_combo_reset_keeps_network(monkeypatch, tmp_path):
    import policy
    from mechanics import mechanism_level

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    (tmp_path / "shot_policy.pt").touch()
    combo = tmp_path / "combo_policy.pt"
    combo.touch()
    load = Mock(return_value=combo)
    monkeypatch.setattr(policy, "load_policy", load)
    level = mechanism_level(505, "combo")
    monkeypatch.setattr(game, "generate_level", lambda number: level)
    propose = Mock(return_value=(Platform(level.ball[0], 160, -15), ""))
    monkeypatch.setattr(policy, "propose_move", propose)
    keys = [pygame.K_n, pygame.K_TAB, pygame.K_a, pygame.K_r, pygame.K_a]
    frames = [[pygame.event.Event(pygame.KEYDOWN, key=k)] for k in keys]
    frames.append([pygame.event.Event(pygame.QUIT)])
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    game.main()
    load.assert_called_once_with(combo)
    assert propose.call_count == 2
    for call in propose.call_args_list:
        assert call.args == (combo, level)


def test_combo_shortcut(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    keys = [pygame.K_j, pygame.K_SPACE, pygame.K_r, pygame.K_e,
            pygame.K_j, pygame.K_e, pygame.K_j, pygame.K_n]
    frames = [[pygame.event.Event(pygame.KEYDOWN, key=k)] for k in keys]
    frames.append([pygame.event.Event(pygame.QUIT)])
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    draw = Mock(wraps=game.draw_scene)
    monkeypatch.setattr(game, "draw_scene", draw)
    status = Mock(wraps=game.draw_status)
    monkeypatch.setattr(game, "draw_status", status)
    game.main()
    scenes = [call.args[1] for call in draw.call_args_list]
    first = game.mechanism_level(3400000, "combo")
    assert scenes[:6] == [first] * 6
    assert scenes[6] == game.mechanism_level(3400001, "combo")
    assert scenes[7] == game.generate_level(2)
    assert draw.call_args_list[1].args[4]
    assert not draw.call_args_list[2].args[4]
    messages = [call.args[2] for call in status.call_args_list]
    assert "Combo 1" in messages[0]
    assert "Combo 2" in messages[6]
    assert "Level 2" in messages[7]


@pytest.mark.parametrize("library", [False, True])
@pytest.mark.parametrize("index, material", [(0, None), (1, "soft"), (2, "ice"), (3, "rough")])
def test_combo_draft(monkeypatch, tmp_path, library, index, material):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    seed = 4399999 + index if material else 3400000
    original = game.mechanism_level(seed, "combo", material)
    wall = original.walls[0 if material else 1]
    x = (wall.start[0] + wall.end[0]) // 2
    y = (wall.start[1] + wall.end[1]) // 2
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (x, game.HEIGHT - y))

    def key(code, mod=0):
        return pygame.event.Event(pygame.KEYDOWN, key=code, mod=mod)

    events = [key(pygame.K_j, pygame.KMOD_SHIFT) for _ in range(index)]
    if not material:
        events.append(key(pygame.K_j))
    events += [
        key(pygame.K_e), pygame.event.Event(pygame.MOUSEWHEEL, y=1),
        key(pygame.K_s), key(pygame.K_e),
        key(pygame.K_e), key(pygame.K_z, pygame.KMOD_CTRL), key(pygame.K_e),
        key(pygame.K_n), key(pygame.K_e),
    ]
    if library:
        events.extend([key(pygame.K_F2), key(pygame.K_RETURN)])
    else:
        events.append(key(pygame.K_l))
    events.extend([key(pygame.K_e), pygame.event.Event(pygame.QUIT)])
    frames = [[event] for event in events]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    draw = Mock(wraps=game.draw_scene)
    status = Mock(wraps=game.draw_status)
    monkeypatch.setattr(game, "draw_scene", draw)
    monkeypatch.setattr(game, "draw_status", status)
    game.main()

    path, = (tmp_path / "custom_levels").glob("*.json")
    saved, platform = game.load_level(path)
    if material:
        assert saved.walls[0].surface == material
        assert saved.walls[0].width == wall.width + 2
        assert saved.walls[1] == original.walls[1]
    else:
        assert saved.walls[1].spring_height == wall.spring_height + 20
        assert saved.walls[0] == original.walls[0]
    offset = max(0, index - 1)
    assert draw.call_args_list[4 + offset].args[1] == saved
    assert draw.call_args_list[7 + offset].args[1] == original
    assert draw.call_args.args[1:3] == (saved, platform)
    messages = [call.args[2] for call in status.call_args_list]
    title = f"{material.title()} slope {index}" if material else "Combo 1"
    assert messages[4 + offset].startswith("Custom level")
    assert messages[7 + offset].startswith(title)
    assert messages[-1].startswith("Custom level")


@pytest.mark.parametrize("material", ["ice", "rough", "soft"])
def test_varied_shot_report(monkeypatch, tmp_path, material):
    import policy
    from mechanics import mechanism_example

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    path = tmp_path / "varied_policy.pt"
    path.touch()
    level, move = mechanism_example(4400000, "combo", material)
    monkeypatch.setattr(game, "generate_level", lambda number: level)
    monkeypatch.setattr(policy, "load_policy", lambda file: file)
    propose = Mock(return_value=(move, ""))
    monkeypatch.setattr(policy, "propose_move", propose)
    keys = [pygame.K_n, pygame.K_a]
    frames = [[pygame.event.Event(pygame.KEYDOWN, key=k)] for k in keys]
    frames.extend([[], [pygame.event.Event(pygame.QUIT)]])
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    monkeypatch.setattr(pygame.time, "get_ticks", Mock(side_effect=range(0, 100000, 10000)))
    status = Mock(wraps=game.draw_status)
    monkeypatch.setattr(game, "draw_status", status)
    game.main()
    propose.assert_called_once_with(path, level, explain=True)
    message = status.call_args.args[2]
    assert "CNN Varied" in message and "Hit" in message
    assert "Spring x1" in message and "Along slope" in message


def test_varied_shortcut(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    event = pygame.event.Event
    varied = event(pygame.KEYDOWN, key=pygame.K_j, mod=pygame.KMOD_SHIFT)
    combo = event(pygame.KEYDOWN, key=pygame.K_j)
    edit = event(pygame.KEYDOWN, key=pygame.K_e)
    reset = event(pygame.KEYDOWN, key=pygame.K_r)
    standard = event(pygame.KEYDOWN, key=pygame.K_n)
    keys = [varied, reset, combo, varied, edit, varied, edit, varied, combo, varied, standard]
    frames = [[key] for key in keys] + [[event(pygame.QUIT)]]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    draw = Mock(wraps=game.draw_scene)
    status = Mock(wraps=game.draw_status)
    monkeypatch.setattr(game, "draw_scene", draw)
    monkeypatch.setattr(game, "draw_status", status)
    game.main()

    scenes = [call.args[1] for call in draw.call_args_list]
    messages = [call.args[2] for call in status.call_args_list]
    for i, frame in enumerate((0, 3, 7, 9)):
        material = ("soft", "ice", "rough", "soft")[i]
        assert scenes[frame] == game.mechanism_level(4400000 + i, "combo", material)
        assert messages[frame].startswith(f"{material.title()} slope {i+1}")
    assert scenes[1] == scenes[0]
    assert scenes[5] == scenes[3]
    assert scenes[2] == game.mechanism_level(3400000, "combo")
    assert scenes[8] == game.mechanism_level(3400001, "combo")
    assert scenes[10] == game.generate_level(2)
    assert messages[10].startswith("Level 2")


def test_slope_controls_fit(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    for name in ("model.pt", "validated_policy.pt", "varied_policy.pt"):
        (tmp_path / name).touch()
    event = pygame.event.Event
    slope = event(pygame.KEYDOWN, key=pygame.K_j, mod=pygame.KMOD_SHIFT)
    frames = [[], [slope], [slope], [slope], [event(pygame.QUIT)]]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    draw = game.draw_status

    def check_status(screen, font, message):
        wrapped = Mock(wraps=font)
        draw(screen, wrapped, message)
        lines = [call.args[0] for call in wrapped.render.call_args_list]
        assert len(lines) <= 2
        assert all(font.size(line)[0] <= game.WIDTH - 32 for line in lines)
        assert " ".join(" ".join(lines).split()) == " ".join(message.split())
        assert "Shift+J" in message and "E edit" in message

    monkeypatch.setattr(game, "draw_status", check_status)
    game.main()


@pytest.mark.parametrize("with_varied", [True, False])
def test_rough_selection(monkeypatch, tmp_path, with_varied):
    import policy

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    rough = tmp_path / "rough_policy.pt"
    varied = tmp_path / "varied_policy.pt"
    rough.touch()
    if with_varied:
        varied.touch()
    load = Mock(return_value=rough)
    propose = Mock(return_value=(None, "Invalid placement"))
    monkeypatch.setattr(policy, "load_rough_policy", load)
    monkeypatch.setattr(policy, "propose_move", propose)
    event = pygame.event.Event
    slope = event(pygame.KEYDOWN, key=pygame.K_j, mod=pygame.KMOD_SHIFT)
    shoot = event(pygame.KEYDOWN, key=pygame.K_a)
    keys = [event(pygame.KEYDOWN, key=pygame.K_TAB), shoot, slope, slope, slope, shoot]
    frames = [[key] for key in keys] + [[event(pygame.QUIT)]]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    status = Mock(wraps=game.draw_status)
    monkeypatch.setattr(game, "draw_status", status)
    game.main()
    messages = [call.args[2] for call in status.call_args_list]
    if with_varied:
        load.assert_called_once_with(rough, varied)
        assert propose.call_count == 2
        assert "Rough auto selected" in messages[0]
        assert messages[1].startswith("CNN Varied:")
        assert messages[5].startswith("Rough:")
    else:
        load.assert_not_called()
        propose.assert_not_called()
        assert "No other network" in messages[0]


@pytest.mark.parametrize("broken", ["rough_policy.pt", "varied_policy.pt"])
def test_rough_load_error(monkeypatch, tmp_path, broken):
    import policy
    from rough_policy import create_rough_policy

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    torch.save(policy.create_policy().state_dict(), tmp_path / "shot_policy.pt")
    torch.save(policy.create_policy().state_dict(), tmp_path / "varied_policy.pt")
    torch.save(create_rough_policy().state_dict(), tmp_path / "rough_policy.pt")
    (tmp_path / broken).write_bytes(b"")
    propose = Mock(return_value=(None, "Invalid placement"))
    monkeypatch.setattr(policy, "propose_move", propose)
    keys = [pygame.K_TAB, pygame.K_TAB, pygame.K_a, pygame.K_TAB, pygame.K_a]
    frames = [[pygame.event.Event(pygame.KEYDOWN, key=k)] for k in keys]
    frames.append([pygame.event.Event(pygame.QUIT)])
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    status = Mock(wraps=game.draw_status)
    monkeypatch.setattr(game, "draw_status", status)
    game.main()
    messages = [call.args[2] for call in status.call_args_list]
    assert messages[2].startswith(f"Cannot load {broken}. Tab to switch")
    assert messages[4].startswith("CNN Base:")
    propose.assert_called_once()


def test_rough_edit_and_undo(monkeypatch, tmp_path):
    import policy
    from rough_policy import create_rough_policy

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    (tmp_path / "rough_policy.pt").touch()
    (tmp_path / "varied_policy.pt").touch()
    network = policy.RoughPolicy(create_rough_policy(), policy.create_policy()).eval()
    calls = []
    network.specialist.register_forward_hook(lambda *args: calls.append("rough"))
    network.varied.register_forward_hook(lambda *args: calls.append("varied"))
    load = Mock(return_value=network)
    monkeypatch.setattr(policy, "load_rough_policy", load)
    level = game.mechanism_level(4400002, "combo", "rough")
    slope = level.walls[0]
    x = (slope.start[0] + slope.end[0]) // 2
    y = (slope.start[1] + slope.end[1]) // 2

    def key(code, mod=0):
        return pygame.event.Event(pygame.KEYDOWN, key=code, mod=mod)

    change = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=2, pos=(x, game.HEIGHT - y))
    shoot = key(pygame.K_a)
    reset = key(pygame.K_r)
    edit = key(pygame.K_e)
    events = [key(pygame.K_TAB)] + [key(pygame.K_j, pygame.KMOD_SHIFT)] * 3
    events += [shoot, reset, edit, change, edit, shoot, reset, edit,
               key(pygame.K_z, pygame.KMOD_CTRL), edit, shoot]
    frames = [[event] for event in events] + [[pygame.event.Event(pygame.QUIT)]]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    draw = Mock(wraps=game.draw_scene)
    monkeypatch.setattr(game, "draw_scene", draw)
    game.main()

    load.assert_called_once()
    assert calls == ["rough", "varied", "rough"]
    scenes = [call.args[1] for call in draw.call_args_list]
    assert scenes[4] == scenes[14] == level
    assert scenes[9].walls[0].surface != "rough"
    assert scenes[9].walls[1] == level.walls[1]


def test_recovery_level_load_and_undo(monkeypatch, tmp_path):
    import policy
    from combined_edits import combined_edit
    from rough_policy import create_rough_policy, rough_features

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    torch.save(policy.create_policy().state_dict(), tmp_path / "varied_policy.pt")
    torch.save(create_rough_policy().state_dict(), tmp_path / "rough_policy.pt")
    network = create_rough_policy()
    with torch.no_grad():
        network[-1].bias.fill_(0.25)
    torch.save(network.state_dict(), tmp_path / "rough_recovery.pt")
    original = game.mechanism_level(4400002, "combo", "rough")
    changed = combined_edit(original, 48)
    path = tmp_path / "custom_levels" / "changed.json"
    path.parent.mkdir()
    game.save_level(path, changed, Platform(150, 160, -9), draft=True)
    restored, _ = game.load_level(path)
    assert restored.ball != original.ball
    assert restored.target != original.target
    assert restored.walls[1].spring_height != original.walls[1].spring_height

    inputs = []
    load = policy.load_rough_policy

    def capture(model, args, output):
        inputs.append(args[0].clone())

    def observe(*args, **kwargs):
        loaded = load(*args, **kwargs)
        assert torch.equal(loaded.specialist[-1].bias, network[-1].bias)
        loaded.specialist.register_forward_hook(capture)
        return loaded

    loader = Mock(side_effect=observe)
    monkeypatch.setattr(policy, "load_rough_policy", loader)

    def key(code, mod=0):
        return pygame.event.Event(pygame.KEYDOWN, key=code, mod=mod)

    shoot = key(pygame.K_a)
    reset = key(pygame.K_r)
    edit = key(pygame.K_e)
    events = [key(pygame.K_TAB)] + [key(pygame.K_j, pygame.KMOD_SHIFT)] * 3
    events += [shoot, reset, edit, key(pygame.K_l), edit, shoot, reset, edit,
               key(pygame.K_z, pygame.KMOD_CTRL), edit, shoot]
    frames = [[event] for event in events] + [[pygame.event.Event(pygame.QUIT)]]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    game.main()

    loader.assert_called_once()
    assert len(inputs) == 3
    assert torch.equal(inputs[0], torch.tensor([rough_features(original)]))
    assert torch.equal(inputs[1], torch.tensor([rough_features(restored)]))
    assert torch.equal(inputs[0], inputs[2])


def run_diagonal_drag(monkeypatch, folder, dx, dy, expected="rough_diagonal.pt"):
    import policy
    from rough_policy import rough_features

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(folder / "game.py"))
    level = game.mechanism_level(4400002, "combo", "rough")
    x, y = level.ball
    moved = game.move_object(level, "ball", (x + dx, y + dy))
    assert moved.ball == (x + dx, y + dy)
    explicit = policy.load_rough_policy(folder / expected, folder / "varied_policy.pt")
    load = policy.load_rough_policy
    inputs = []
    predictions = []

    def record(model, args, output):
        inputs.append(args[0])
        predictions.append(output)

    def observe(*args, **kwargs):
        auto = load(*args, **kwargs)
        for name, value in auto.specialist.state_dict().items():
            assert torch.equal(value, explicit.specialist.state_dict()[name])
        auto.specialist.register_forward_hook(record)
        return auto

    loader = Mock(side_effect=observe)
    monkeypatch.setattr(policy, "load_rough_policy", loader)
    event = pygame.event.Event

    def key(code, mod=0):
        return event(pygame.KEYDOWN, key=code, mod=mod)

    shoot, reset, edit = key(pygame.K_a), key(pygame.K_r), key(pygame.K_e)
    events = [key(pygame.K_TAB)] + [key(pygame.K_j, pygame.KMOD_SHIFT)] * 3
    events += [shoot, reset, edit,
               event(pygame.MOUSEBUTTONDOWN, button=1, pos=(x, game.HEIGHT - y)),
               event(pygame.MOUSEMOTION, pos=(x + dx, game.HEIGHT - y)),
               event(pygame.MOUSEMOTION, pos=(x + dx, game.HEIGHT - y - dy)),
               event(pygame.MOUSEBUTTONUP, button=1, pos=(x + dx, game.HEIGHT - y - dy)),
               edit, shoot, reset, edit, key(pygame.K_z, pygame.KMOD_CTRL), edit, shoot]
    frames = [[item] for item in events] + [[event(pygame.QUIT)]]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    game.main()

    loader.assert_called_once()
    assert len(inputs) == len(predictions) == 3
    with torch.inference_mode():
        for features, prediction in zip(inputs, predictions, strict=True):
            torch.testing.assert_close(prediction, explicit.specialist(features))
    torch.testing.assert_close(predictions[0], predictions[2])
    if dx == 0:
        assert inputs[0][0, 0] != inputs[1][0, 0]
        torch.testing.assert_close(inputs[0][:, 1:], inputs[1][:, 1:])
    for features, scene in zip(inputs, (level, moved, level), strict=True):
        torch.testing.assert_close(features, torch.tensor([rough_features(scene)]))


@pytest.mark.parametrize("dx, dy", [(25, -40), (-15, 21)])
def test_diagonal_drag_and_undo(monkeypatch, tmp_path, dx, dy):
    import policy
    from rough_policy import create_rough_policy

    torch.save(policy.create_policy().state_dict(), tmp_path / "varied_policy.pt")
    for filename in ("rough_policy.pt", "rough_precision.pt", "rough_diagonal.pt"):
        torch.save(create_rough_policy().state_dict(), tmp_path / filename)
    run_diagonal_drag(monkeypatch, tmp_path, dx, dy)


@pytest.mark.parametrize("failure, expected", [
    (None, "rough_lowered.pt"),
    ("empty", "rough_diagonal.pt"),
    ("wrong shape", "rough_diagonal.pt"),
    ("nan", "rough_diagonal.pt"),
])
def test_lowered_drag_and_undo(monkeypatch, tmp_path, failure, expected):
    import policy
    from rough_policy import create_rough_policy

    varied = policy.create_policy().state_dict()
    torch.save(varied, tmp_path / "varied_policy.pt")
    for filename in ("rough_policy.pt", "rough_diagonal.pt"):
        torch.save(create_rough_policy().state_dict(), tmp_path / filename)
    path = tmp_path / "rough_lowered.pt"
    if failure == "empty":
        path.write_bytes(b"")
    elif failure == "wrong shape":
        torch.save(varied, path)
    else:
        network = create_rough_policy()
        if failure == "nan":
            with torch.no_grad():
                network[-1].bias.fill_(float("nan"))
        torch.save(network.state_dict(), path)
    previous = path.read_bytes()
    run_diagonal_drag(monkeypatch, tmp_path, -25, -40, expected)
    assert path.read_bytes() == previous


@pytest.mark.parametrize("drop", [30, 43, 45, 55])
@pytest.mark.parametrize("failure, expected", [
    (None, "rough_drops.pt"),
    ("empty", "rough_lowered.pt"),
    ("missing", "rough_lowered.pt"),
])
def test_vertical_drag_and_undo(monkeypatch, tmp_path, drop, failure, expected):
    import policy
    from rough_policy import create_rough_policy

    torch.save(policy.create_policy().state_dict(), tmp_path / "varied_policy.pt")
    for filename in ("rough_policy.pt", "rough_diagonal.pt", "rough_lowered.pt"):
        torch.save(create_rough_policy().state_dict(), tmp_path / filename)
    path = tmp_path / "rough_drops.pt"
    if failure == "empty":
        path.touch()
    elif failure is None:
        torch.save(create_rough_policy().state_dict(), path)

    before = {file.name: file.read_bytes() for file in tmp_path.glob("*.pt")}
    run_diagonal_drag(monkeypatch, tmp_path, 0, -drop, expected)
    after = {file.name: file.read_bytes() for file in tmp_path.glob("*.pt")}
    assert before == after
