import json

from editor import move_object, pick_object, save_level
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
