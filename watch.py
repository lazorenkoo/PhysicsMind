import argparse
from dataclasses import replace
from pathlib import Path

import pygame

from game import MATCH_SIZE, draw_match
from replay import load_replay


def watch(filename):
    level, replay, initial = load_replay(filename)
    match = replace(initial)
    pygame.init()
    screen = pygame.display.set_mode(MATCH_SIZE)
    pygame.display.set_caption("PhysicsMind")
    font = pygame.font.Font(None, 24)
    clock = pygame.time.Clock()
    start = pygame.time.get_ticks()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return
                if event.key == pygame.K_r:
                    match = replace(initial)
                    start = pygame.time.get_ticks()

        elapsed = (pygame.time.get_ticks() - start) / 1000
        if replay.complete(elapsed):
            match.record(replay.player.hit, replay.model.hit)
        message = "Replay    R to restart    Esc to exit"
        draw_match(screen, font, match, level, replay.player_move, replay, elapsed, message)
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Watch a saved round")
    parser.add_argument("file", type=Path, nargs="?")
    filename = parser.parse_args().file
    if filename is None:
        folder = Path(__file__).parent / "replays"
        filename = max(folder.glob("*/round-*.json"), default=None)
        if filename is None:
            parser.error("No saved rounds found")
    try:
        watch(filename)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    finally:
        pygame.quit()
