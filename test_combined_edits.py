import pytest

from combined_edits import combined_edit, combined_groups
from compare_refined import rough_levels
from rough_policy import rough_features


def test_combined_edits():
    level = rough_levels(7700000, 1)[0]
    for i in range(64):
        changed = combined_edit(level, i)
        assert changed.ball[0] != level.ball[0]
        assert changed.target[1] != level.target[1]
        assert changed.walls[1].spring_height != level.walls[1].spring_height
        assert (changed.ball[1] != level.ball[1]) == (i % 32 >= 16)
        assert (changed.target[0] != level.target[0]) == (i >= 32)
        assert changed.walls[0] == level.walls[0]


def test_combined_groups():
    groups = combined_groups(7700100, 2)
    assert len(groups["combined"]) == 8
    assert sum(map(len, groups.values())) == 16
    originals = rough_levels(7700108, 8)
    for i, changed in enumerate(groups["combined"]):
        assert changed == combined_edit(originals[i], i)
        assert rough_features(changed) is not None
    with pytest.raises(ValueError):
        combined_groups(7700100, 0)


def test_combined_training(tmp_path, monkeypatch):
    from unittest.mock import Mock, call
    import torch
    import train_combined as training

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "rough_ball.pt"
    output = tmp_path / "rough_combined.pt"
    torch.save(training.create_rough_policy().state_dict(), source)
    previous = source.read_bytes()
    groups = Mock(side_effect=[{"combined": [1, 2]}, {"combined": [3]}])
    weights = training.create_rough_policy().state_dict()
    fit = Mock(return_value=(weights, 80, 1))
    scores = {"combined": 1}
    monkeypatch.setattr(training, "combined_groups", groups)
    monkeypatch.setattr(training, "train", fit)
    monkeypatch.setattr(training, "group_hits", Mock(return_value=scores))

    assert training.train_combined(output) == (80, scores)
    assert groups.call_args_list == [call(7800000, 384), call(7900000, 96)]
    assert fit.call_args.args[1:] == ([1, 2], [3])
    assert fit.call_args.kwargs == {"steps": 400, "lr": 0.0001, "noise_scale": 0.8}
    saved = training.load_weights(training.create_rough_policy(), output)
    for key, value in saved.state_dict().items():
        assert torch.equal(value, weights[key])
    assert source.read_bytes() == previous
    with pytest.raises(FileExistsError):
        training.train_combined(output)
    fit.assert_called_once()


def test_compare_combined(monkeypatch, capsys):
    import compare_combined as comparison

    groups = {
        "target": [0, 1],
        "spring": [2, 2],
        "ball": [3, 1],
        "unchanged": [3, 3],
        "combined": [0, 1, 1, 1],
    }

    def counts(reference, candidate, levels):
        assert (reference, candidate) == ("old", "new")
        return [levels.count(i) for i in range(4)]

    monkeypatch.setattr(comparison, "paired_counts", counts)
    results = comparison.compare_groups("old", "new", groups)
    assert results["single"] == [1, 2, 2, 1]
    assert results["unchanged"] == [0, 0, 0, 2]
    assert results["combined"] == [1, 3, 0, 0]
    output = capsys.readouterr().out
    assert "Single edit levels 6 Ball 3 Combined 3" in output
    assert "combined levels 4 Ball 0 Combined 3" in output


def test_ball_shift_groups():
    from compare_heights import ball_shifts

    groups = ball_shifts(8210000, 24)
    assert sorted(groups) == [-40, -25, -10, 10, 25, 40]
    for levels in groups.values():
        assert len(levels) == 4
        assert sum(level.ball[0] < level.target[0] for level in levels) == 2
    with pytest.raises(ValueError):
        ball_shifts(8210000, 13)


def test_height_totals(monkeypatch, capsys):
    import compare_heights as comparison

    groups = {10: [1, 2], -10: [3]}
    monkeypatch.setattr(comparison, "paired_counts",
                        lambda a, b, levels: [0, len(levels), 0, 0])
    assert comparison.compare_heights(None, None, groups) == [0, 3, 0, 0]
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("Height -10 levels 1")
    assert lines[1].startswith("Height +10 levels 2")
    assert lines[2].startswith("All heights levels 3")
