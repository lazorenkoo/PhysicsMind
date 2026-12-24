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


def test_low_start_totals(monkeypatch, capsys):
    from collections import Counter
    import compare_low_starts as comparison

    slope = Wall((300, 240), (460, 180), "rough")
    low = Level(ball=(80, 400), walls=(slope,))
    high = replace(low, ball=(80, 460))
    near = replace(low, ball=(150, 400))
    miss = "miss after spring"
    outcomes = {low: (miss, "hit"), high: ("hit", "hit"), near: ("hit", miss)}

    def changes(reference, candidate, scenes):
        assert (reference, candidate) == ("old", "new")
        return Counter(outcomes[level] for level in scenes)

    monkeypatch.setattr(comparison, "transitions", changes)
    levels = [low, high, near, low]
    counts = comparison.compare_low_starts("old", "new", levels)
    assert counts == [0, 2, 1, 1]
    output = capsys.readouterr().out
    assert "low far levels 2 Diagonal 0 Lowered 2" in output
    assert "Low starts levels 4 Diagonal 2 Lowered 3" in output
    assert output.endswith("Spring misses 2 1 recovered 2 lost 1\n")


def test_drop_comparison(monkeypatch, capsys):
    from collections import Counter
    from unittest.mock import Mock, call
    import compare_drops as comparison

    generate = Mock(side_effect=[{-10: [1], 10: [2]}, {25: [3]}])
    changes = Mock(side_effect=[Counter({("hit", "hit"): 2}),
                                Counter({("miss after spring", "hit"): 1})])
    monkeypatch.setattr(comparison, "lowered_groups", generate)
    monkeypatch.setattr(comparison, "transitions", changes)
    counts = comparison.compare_drops("old", "new", 11400000, 12, (30, 45))
    assert generate.call_args_list == [call(11400000, 12, drop=30),
                                       call(11400012, 12, drop=45)]
    assert changes.call_args_list == [call("old", "new", [1, 2]), call("old", "new", [3])]
    assert counts == [0, 1, 0, 2]
    assert "All drops levels 3 Diagonal 2 Lowered 3" in capsys.readouterr().out


def test_invalid_drops():
    import pytest
    from compare_drops import compare_drops

    for drops in ((), (30, 30)):
        with pytest.raises(ValueError, match="distinct drops"):
            compare_drops(None, None, 11400000, 12, drops)
