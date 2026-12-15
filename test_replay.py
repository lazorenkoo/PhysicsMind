import json

import pytest

from match import RoundReplay
from physics import Level, Platform, simulate
from replay import load_round, save_round


@pytest.fixture
def saved_round(tmp_path):
    level = Level(wall_height=100)
    player = Platform(150, 160, -11)
    model = Platform(150, 160, 0)
    replay = RoundReplay(
        player, model,
        simulate(level, player, record=True),
        simulate(level, model, record=True),
    )
    path = save_round(tmp_path / "rounds" / "1.json", level, replay)
    return path, level, replay


def test_replay_round_trip(saved_round):
    path, level, replay = saved_round
    assert replay.player.hit and not replay.model.hit
    assert load_round(path) == (level, replay)
    with pytest.raises(FileExistsError):
        save_round(path, level, replay)
    assert load_round(path) == (level, replay)


@pytest.mark.parametrize("field, value", [
    ("version", 2),
    ("time_step", 0),
    ("level", None),
    ("round", {}),
])
def test_invalid_replay(saved_round, field, value):
    path, _, _ = saved_round
    data = json.loads(path.read_text())
    data[field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_round(path)


def test_watch_restart(saved_round, monkeypatch):
    from unittest.mock import Mock

    import pygame
    import watch
    from match import Match

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    path, level, replay = saved_round
    match = Match(current=4, player_score=2, model_score=1)
    filename = save_round(path.with_name("4.json"), level, replay, match)
    scores = []

    def capture(screen, font, state, *args):
        scores.append((state.current, state.player_score, state.model_score))
        watch_draw(screen, font, state, *args)

    watch_draw = watch.draw_match
    monkeypatch.setattr(watch, "draw_match", capture)
    restart = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r)
    exit_key = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)
    frames = [[], [], [], [restart], [exit_key]]
    ticks = [0, 0, 5100, 5200, 5300, 5300]
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    monkeypatch.setattr(pygame.time, "get_ticks", Mock(side_effect=ticks))
    try:
        watch.watch(filename)
    finally:
        pygame.quit()

    assert scores == [(4, 2, 1), (4, 3, 1), (4, 3, 1), (4, 2, 1)]


@pytest.mark.parametrize("value", [None, "5", True, float("inf")])
def test_bad_coordinate(saved_round, value):
    path, _, _ = saved_round
    data = json.loads(path.read_text())
    data["round"]["player"]["trajectory"][0][0] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_round(path)
