from dataclasses import dataclass
from math import cos, radians, sin, sqrt

import pymunk


WIDTH = 800
HEIGHT = 600
BALL_RADIUS = 12
WALL_WIDTH = 16
PLATFORM_LENGTH = 140
PLATFORM_RADIUS = 5
TIME_STEP = 1 / 120
SPRING_HEIGHT = 180

# Elasticity and friction
MATERIALS = {
    "normal": (0.7, 0.8),
    "soft": (0, 0.8),
    "ice": (0.1, 0.01),
    "rubber": (1, 0.9),
    "rough": (0, 1.2),
    "belt": (0, 1),
    "reverse belt": (0, 1),
}


@dataclass(frozen=True)
class Wall:
    start: tuple
    end: tuple
    surface: str = "normal"
    width: int = WALL_WIDTH
    spring_height: int = SPRING_HEIGHT

    def __post_init__(self):
        if type(self.width) is not int or not 4 <= self.width <= 64:
            raise ValueError("Invalid wall width")
        if type(self.spring_height) is not int or not 20 <= self.spring_height <= HEIGHT:
            raise ValueError("Invalid spring height")

    def collider(self):
        shape = pymunk.Segment(None, self.start, self.end, self.width / 2)
        shape.update(pymunk.Transform.identity())
        return shape


@dataclass(frozen=True)
class Level:
    ball: tuple[float, float] = (150, 520)
    target: tuple[float, float] = (580, 180)
    target_radius: float = 32
    wall_x: float = 360
    wall_height: float = 110
    walls: tuple[Wall, ...] | None = None

    def segments(self):
        if self.walls is not None:
            return self.walls
        return (Wall((self.wall_x, 0), (self.wall_x, self.wall_height)),)


@dataclass(frozen=True)
class Platform:
    x: float
    y: float
    angle: float

    def endpoints(self):
        angle = radians(self.angle)
        dx = cos(angle) * PLATFORM_LENGTH / 2
        dy = sin(angle) * PLATFORM_LENGTH / 2
        return (self.x - dx, self.y - dy), (self.x + dx, self.y + dy)


def add_platform(space, platform):
    start, end = platform.endpoints()
    board = pymunk.Segment(space.static_body, start, end, PLATFORM_RADIUS)
    board.elasticity = 1
    space.add(board)


def launch_ball(arbiter, space, data):
    if not arbiter.is_first_contact or arbiter.normal.y < 0.7:
        return
    spring, ball = arbiter.shapes
    body = ball.body
    top = spring.a.y + spring.radius + BALL_RADIUS
    body.position = body.position.x, top
    gravity = -space.gravity.y
    speed = sqrt(2 * gravity * spring.spring_height) - gravity * TIME_STEP / 2
    body.velocity = body.velocity.x, speed
    body.spring_launches += 1


def slow_roll(arbiter, space, data):
    body = arbiter.shapes[1].body
    tangent = arbiter.normal.perpendicular()
    body.velocity -= tangent * body.velocity.dot(tangent) * 0.025
    body.angular_velocity *= 0.975


def add_obstacles(space, level):
    floor = pymunk.Segment(space.static_body, (0, 0), (WIDTH, 0), 0)
    floor.elasticity = 0.4
    floor.friction = 0.8

    if level.walls is not None:
        space.add(floor)
        space.on_collision(1, 2, post_solve=launch_ball)
        space.on_collision(3, 2, post_solve=slow_roll)
        for item in level.walls:
            wall = pymunk.Segment(space.static_body, item.start, item.end, item.width / 2)
            if item.surface == "spring":
                wall.spring_height = item.spring_height
                wall.collision_type = 1
                wall.elasticity = 0
                wall.friction = 0
            else:
                wall.elasticity, wall.friction = MATERIALS[item.surface]
                if item.surface in ("belt", "reverse belt"):
                    speed = 240 if item.surface == "belt" else -240
                    wall.surface_velocity = (wall.b - wall.a).normalized() * speed
                if item.surface == "rough":
                    wall.collision_type = 3
            space.add(wall)
        return

    left = level.wall_x - WALL_WIDTH / 2
    right = level.wall_x + WALL_WIDTH / 2
    wall = pymunk.Poly(space.static_body, [
        (left, 0),
        (right, 0),
        (right, level.wall_height),
        (left, level.wall_height),
    ])
    wall.elasticity = 0.7
    wall.friction = 0.5
    space.add(floor, wall)


def create_world(level, platform=None):
    space = pymunk.Space()
    space.gravity = (0, -900)

    add_obstacles(space, level)
    if platform is not None:
        add_platform(space, platform)

    ball = pymunk.Body()
    ball.spring_launches = 0
    ball.position = level.ball
    shape = pymunk.Circle(ball, BALL_RADIUS)
    if level.walls is not None:
        shape.collision_type = 2
        shape.friction = 0.7
    shape.mass = 1
    shape.elasticity = 0.9
    space.add(ball, shape)
    return space, ball


@dataclass
class Result:
    hit: bool
    trajectory: list[tuple[float, float]]
    spring_launches: int = 0


def simulate(level, platform=None, record=False):
    space, ball = create_world(level, platform)
    trajectory = [level.ball] if record else []
    max_steps = int(5 / TIME_STEP)

    for _ in range(max_steps):
        space.step(TIME_STEP)
        x, y = ball.position
        if record:
            trajectory.append((x, y))

        # The whole ball must fit inside the ring.
        distance = ball.position.get_distance(level.target)
        if distance + BALL_RADIUS <= level.target_radius:
            return Result(True, trajectory, ball.spring_launches)

        if x < -BALL_RADIUS or x > WIDTH + BALL_RADIUS or y < -BALL_RADIUS:
            break

    return Result(False, trajectory, ball.spring_launches)


def placement_error(level, platform):
    right = level.wall_x - WALL_WIDTH / 2
    if level.walls is not None:
        right = WIDTH
        for item in level.walls:
            if item.collider().segment_query(*platform.endpoints(), PLATFORM_RADIUS):
                return "Platform overlaps an obstacle"
    for x, y in platform.endpoints():
        if x < PLATFORM_RADIUS or x > right - PLATFORM_RADIUS:
            return "Platform outside placement area"
        if y < PLATFORM_RADIUS or y >= level.ball[1] - BALL_RADIUS - PLATFORM_RADIUS:
            return "Platform outside height limits"
    return None


def can_place(level, platform):
    return placement_error(level, platform) is None
