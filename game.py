import pygame

from physics import (
    BALL_RADIUS, HEIGHT, PLATFORM_RADIUS, WALL_WIDTH, WIDTH, Level, Platform,
)


def screen_point(point):
    x, y = point
    return round(x), HEIGHT - round(y)


def draw_scene(screen, level, platform, ball):
    screen.fill("#101827")
    wall = pygame.Rect(0, 0, WALL_WIDTH, level.wall_height)
    wall.midbottom = (level.wall_x, HEIGHT)
    pygame.draw.rect(screen, "#64748b", wall)
    pygame.draw.line(screen, "#94a3b8", (0, HEIGHT), (WIDTH, HEIGHT), 3)

    target = screen_point(level.target)
    pygame.draw.circle(screen, "#4ade80", target, level.target_radius, 4)

    start, end = map(screen_point, platform.endpoints())
    color = "#fbbf24"
    pygame.draw.line(screen, color, start, end, PLATFORM_RADIUS * 2)
    for point in (start, end):
        pygame.draw.circle(screen, color, point, PLATFORM_RADIUS)

    pygame.draw.circle(screen, "#fb5267", screen_point(ball), BALL_RADIUS)


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT + 48))
    pygame.display.set_caption("PhysicsMind")
    clock = pygame.time.Clock()
    level = Level()
    platform = Platform(150, 160, -15)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        draw_scene(screen, level, platform, level.ball)
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
