import json

from editor import add_spring, edit_wall, wall_drag, move_object, pick_object, save_level
from physics import Level, Platform, simulate


def test_edit_and_save(tmp_path):
    level = Level()
    assert pick_object(level, (360, 110)) == "wall"
    level = move_object(level, "wall", (365, 100))
    assert level.wall_x == 365 and level.wall_height == 100
    assert move_object(level, "target", (100, 120)) == level
    assert move_object(level, "ball", (500, 300)) == level

    solution = Platform(150, 160, -11)
    assert simulate(level, solution).hit
    path = tmp_path / "custom_levels" / "example.json"
    save_level(path, level, solution)
    data = json.loads(path.read_text())
    assert data["level"]["wall_x"] == 365
    assert Platform(**data["solution"]) == solution


def test_edit_spring(tmp_path):
    level = Level()
    assert add_spring(level, level.ball) == level
    assert add_spring(level, (10, 50)) == level
    level = add_spring(level, (200, 300))
    drag = wall_drag(level, (170, 300))
    assert edit_wall(level, drag, (170, 300), "surface") == level
    moved = edit_wall(level, drag, (180, 240))
    spring = moved.walls[-1]
    assert spring.start == (180, 240)
    assert spring.end == (240, 240)
    path = tmp_path / "spring.json"
    save_level(path, moved, Platform(150, 100, 0))
    assert json.loads(path.read_text())["level"]["walls"][-1]["surface"] == "spring"
    assert len(edit_wall(moved, wall_drag(moved, spring.end), spring.end, "delete").walls) == 1
