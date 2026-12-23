from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import edit_outcomes as outcomes


@pytest.mark.parametrize("hit, launches, rolled, expected", [
    (True, 1, True, "hit"),
    (True, 0, False, "hit"),
    (False, 1, False, "miss after spring"),
    (False, 0, True, "slope without launch"),
    (False, 0, False, "no detected roll or launch"),
])
def test_outcome(monkeypatch, hit, launches, rolled, expected):
    slope = SimpleNamespace(surface="rough")
    level = SimpleNamespace(walls=(SimpleNamespace(surface="spring"), slope))
    result = SimpleNamespace(hit=hit, spring_launches=launches, trajectory=[])
    predict = Mock(return_value=object())
    monkeypatch.setattr(outcomes, "propose_move", predict)
    monkeypatch.setattr(outcomes, "simulate", Mock(return_value=result))
    monkeypatch.setattr(outcomes, "follows_slope", Mock(return_value=rolled))
    assert outcomes.shot_outcome(None, level) == expected
    predict.assert_called_once_with(None, level)


def test_invalid_predictions(monkeypatch):
    monkeypatch.setattr(outcomes, "propose_move", Mock(return_value=None))
    counts = outcomes.measure_edits(None, {"ball": [1, 2], "target": []})
    assert counts["ball"] == {"invalid": 2}
    assert counts["target"].total() == 0
