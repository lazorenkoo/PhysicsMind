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


def test_lowered_checkpoint(tmp_path, monkeypatch):
    from unittest.mock import Mock, call
    import pytest
    import torch
    import train_diagonal as training
    import train_lowered as lowered

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "rough_diagonal.pt"
    output = tmp_path / "rough_lowered.pt"
    torch.save(training.create_rough_policy().state_dict(), source)
    previous = source.read_bytes()
    groups = Mock(side_effect=[{"lowered": [1]}, {"lowered": [2], "diagonal": [3]}])
    weights = training.create_rough_policy().state_dict()
    fit = Mock(return_value=(weights, 120, 1))
    scores = {"lowered": 1}
    monkeypatch.setattr(lowered, "low_training_groups", groups)
    monkeypatch.setattr(training, "train", fit)
    monkeypatch.setattr(training, "group_hits", Mock(return_value=scores))

    assert lowered.train_lowered(output) == (120, scores)
    assert groups.call_args_list == [call(11000000, 4), call(10900000, 12)]
    assert fit.call_args.args[1:] == ([2, 3], [1])
    assert fit.call_args.kwargs == {"steps": 480, "lr": 0.00007, "noise_scale": 0.7}
    saved = training.load_weights(training.create_rough_policy(), output)
    for key, value in saved.state_dict().items():
        assert torch.equal(value, weights[key])
    assert source.read_bytes() == previous
    with pytest.raises(FileExistsError):
        lowered.train_lowered(output)
    fit.assert_called_once()
