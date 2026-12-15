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
