import json
from dataclasses import asdict
from math import isfinite
from pathlib import Path

from match import Match, RoundReplay
from physics import TIME_STEP, Level, Platform, Result, Wall


def save_round(filename, level, replay, match=None):
    data = {
        "version": 1,
        "time_step": TIME_STEP,
        "level": asdict(level),
        "round": asdict(replay),
    }
    if match is not None:
        data["match"] = asdict(match)
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, allow_nan=False)
    return path


def read_result(data):
    points = [tuple(point) for point in data["trajectory"]]
    if not points or any(len(point) != 2 for point in points):
        raise ValueError("Invalid trajectory")
    for point in points:
        if not all(type(n) in (int, float) and isfinite(n) for n in point):
            raise ValueError("Invalid trajectory coordinates")
    if not isinstance(data["hit"], bool):
        raise ValueError("Invalid shot result")
    launches = data.get("spring_launches", 0)
    if type(launches) is not int or launches < 0:
        raise ValueError("Invalid spring count")
    return Result(data["hit"], points, launches)


def load_replay(filename):
    with Path(filename).open(encoding="utf-8") as file:
        data = json.load(file)

    try:
        if data["version"] != 1 or data["time_step"] != TIME_STEP:
            raise ValueError("Unsupported replay format")

        scene = data["level"]
        scene["ball"] = tuple(scene["ball"])
        scene["target"] = tuple(scene["target"])
        if scene.get("walls") is not None:
            scene["walls"] = tuple(
                Wall(**dict(w, start=tuple(w["start"]), end=tuple(w["end"]))) for w in scene["walls"]
            )
        level = Level(**scene)
        shots = data["round"]
        replay = RoundReplay(
            Platform(**shots["player_move"]),
            Platform(**shots["model_move"]),
            read_result(shots["player"]),
            read_result(shots["model"]),
        )
        match = Match(**data.get('match', {'rounds': 1}))
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError("Invalid replay data") from error
    return level, replay, match


def load_round(filename):
    level, replay, _ = load_replay(filename)
    return level, replay
