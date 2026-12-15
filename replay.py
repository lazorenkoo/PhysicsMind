import json
from dataclasses import asdict
from pathlib import Path

from physics import TIME_STEP


def save_round(filename, level, replay):
    data = {
        "version": 1,
        "time_step": TIME_STEP,
        "level": asdict(level),
        "round": asdict(replay),
    }
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, allow_nan=False)
    return path
