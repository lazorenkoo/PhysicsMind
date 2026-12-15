from unittest.mock import Mock

import pygame
import torch

import game
from heatmap import check_map, grid_moves, predict_map
from model import create_model
from physics import Level, Platform, can_place, simulate


def test_hit_map():
    level = Level()
    moves = grid_moves(level, -11, step=40)
    scores = predict_map(create_model(), level, moves)
    assert set(scores) == set(moves)
    assert all(0 <= score <= 1 for score in scores.values())
    assert all(can_place(level, move) for move in moves)
    hits = set(check_map(level, moves))
    assert hits == {move for move in moves if simulate(level, move).hit}


def test_map_controls(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(game, "__file__", str(tmp_path / "game.py"))
    torch.save(create_model().state_dict(), tmp_path / "model.pt")

    event = pygame.event.Event
    frames = [
        [event(pygame.KEYDOWN, key=pygame.K_h)],
        [event(pygame.MOUSEWHEEL, y=4)],
        [event(pygame.KEYDOWN, key=pygame.K_c)],
        [event(pygame.MOUSEBUTTONDOWN, button=1, pos=(140, 440))],
        [event(pygame.MOUSEMOTION, pos=(153, 427))],
        [event(pygame.MOUSEBUTTONUP, button=1, pos=(153, 427))],
        [event(pygame.MOUSEMOTION, pos=(201, 450))],
        [event(pygame.MOUSEWHEEL, y=-1)],
        [event(pygame.KEYDOWN, key=pygame.K_SPACE)],
        [event(pygame.QUIT)],
    ]
    draw = Mock(wraps=game.draw_map)
    shot = Mock(wraps=game.simulate)
    monkeypatch.setattr(pygame.event, "get", Mock(side_effect=frames))
    monkeypatch.setattr(game, "draw_map", draw)
    monkeypatch.setattr(game, "simulate", shot)
    game.main()

    assert draw.call_count == 8
    assert not draw.call_args_list[1].args[2]
    assert draw.call_args_list[2].args[2]
    assert draw.call_args_list[6].args[2]
    assert not draw.call_args_list[7].args[2]
    assert shot.call_args.args[1] == Platform(153, 173, -12)
