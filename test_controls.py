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
