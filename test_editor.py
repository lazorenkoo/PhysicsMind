import json

import pytest

from editor import adjust_wall, duplicate_wall, load_level, add_spring, edit_wall, wall_drag, move_object, pick_object, save_level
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


def test_load_draft_and_old_solution(tmp_path):
    path = tmp_path / "draft.json"
    level = add_spring(Level(), (200, 300))
    level = edit_wall(level, wall_drag(level, (360, 60)), (360, 60), "surface")
    platform = Platform(150, 100, -10)
    save_level(path, level, platform, draft=True)
    assert load_level(path) == (level, platform)
    data = json.loads(path.read_text())
    assert "solution" not in data
    data["level"]["walls"][1]["end"][1] += 5
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_level(path)
    old = tmp_path / "old.json"
    save_level(old, Level(), platform)
    data = json.loads(old.read_text())
    del data["level"]["walls"]
    old.write_text(json.dumps(data))
    assert load_level(old) == (Level(), platform)


def test_material_cycle(tmp_path):
    level = Level()
    point = (360, 60)
    board = Platform(150, 100, -10)
    for name in ("soft", "ice", "rubber", "rough", "belt", "reverse belt", "normal"):
        level = edit_wall(level, wall_drag(level, point), point, "surface")
        assert level.walls[0].surface == name
        path = tmp_path / (name + ".json")
        save_level(path, level, board, draft=True)
        assert load_level(path) == (level, board)


def test_adjust_objects(tmp_path):
    level = add_spring(Level(), (200, 300))
    level = adjust_wall(level, (360, 60), 10)
    assert level.walls[0].width == 36
    assert wall_drag(level, (376, 60))[0] == 0
    level = adjust_wall(level, (200, 300), 3)
    level = duplicate_wall(level, (200, 300))
    assert level.walls[-1].spring_height == 240
    path = tmp_path / "objects.json"
    save_level(path, level, Platform(150, 100, -10), draft=True)
    assert load_level(path)[0] == level
    data = json.loads(path.read_text())
    for wall in data["level"]["walls"]:
        del wall["width"], wall["spring_height"]
    path.write_text(json.dumps(data))
    old, _ = load_level(path)
    assert old.walls[0].width == 16
    assert old.walls[-1].spring_height == 180
