from dataclasses import replace

from physics import Level, Wall
from slope_gaps import gap_groups, slope_gap
from training_levels import mirror_level


def test_slope_gap_orientation():
    slope = Wall((300, 240), (460, 180), "rough")
    spring = Wall((520, 100), (580, 100), "spring")
    level = Level(ball=(120, 400), walls=(spring, slope))
    reverse = replace(slope, start=slope.end, end=slope.start)
    assert slope_gap(level) == (180, 160)
    assert slope_gap(mirror_level(level)) == (180, 160)
    assert slope_gap(replace(level, walls=(reverse, spring))) == (180, 160)


def test_gap_boundaries():
    slope = Wall((300, 240), (460, 180), "rough")
    levels = [Level(ball=(x, y), walls=(slope,))
              for x in (100, 101) for y in (419, 420)]
    groups = gap_groups(levels)
    assert groups["low", "far"] == [levels[0]]
    assert groups["high", "far"] == [levels[1]]
    assert groups["low", "near"] == [levels[2]]
    assert groups["high", "near"] == [levels[3]]


def test_lowered_balance(monkeypatch):
    import pytest
    import lowered_training as training

    right = Level(ball=(100, 400), target=(700, 200), walls=())
    left = mirror_level(right)
    invalid = replace(right, ball=(110, 400))
    monkeypatch.setattr(training, "rough_features", lambda level: None if level is invalid else [1])
    pool = {dx: [invalid, right, right, left] for dx in training.DISTANCES}
    assert training.select_lowered(pool, 1) == [right, left] * 6
    with pytest.raises(ValueError, match="Too few"):
        training.select_lowered(pool, 2)


def test_lowered_split(monkeypatch):
    from unittest.mock import Mock
    import lowered_training as training

    pool = Mock(return_value={})
    select = Mock(return_value=[1])
    mixed = Mock(return_value={"diagonal": [2]})
    monkeypatch.setattr(training, "lowered_groups", pool)
    monkeypatch.setattr(training, "select_lowered", select)
    monkeypatch.setattr(training, "training_groups", mixed)
    groups = training.low_training_groups(10900000, 12)
    assert groups == {"diagonal": [2], "lowered": [1]}
    pool.assert_called_once_with(10900000, 1752, drop=40)
    select.assert_called_once_with({}, 144)
    mixed.assert_called_once_with(10901752, 12)
