from collections import Counter
from unittest.mock import Mock

import drop_directions as drops


def test_vertical_drop():
    groups = drops.drop_groups(11610000, 12, 45)
    originals = drops.rough_levels(11610012, 2)
    assert len(groups) == 7
    for level, moved in zip(originals, groups[0], strict=True):
        x, y = level.ball
        assert moved.ball == (x, y - 45)
        assert moved.walls == level.walls
        assert moved.target == level.target


def test_vertical_excluded_from_diagonal_total(monkeypatch, capsys):
    miss = "miss after spring"
    groups = {-10: [(miss, "hit")], 0: [("hit", miss)], 10: [("hit", "hit")]}
    changes = Mock(side_effect=lambda old, new, levels: Counter(levels))
    monkeypatch.setattr(drops, "transitions", changes)
    counts = drops.compare_directions(None, None, groups)
    assert counts == [0, 1, 0, 1]
    assert changes.call_count == 3
    assert "Diagonal only levels 2 Diagonal 1 Lowered 2" in capsys.readouterr().out


def test_drop_training_seeds(monkeypatch):
    from unittest.mock import call
    import drop_training as training

    pool = Mock(return_value={})
    mixed = Mock(return_value={"ball": [1]})
    select = Mock(side_effect=lambda group, n, distances=training.DISTANCES:
                  [2] * (len(distances) * n * 2))
    monkeypatch.setattr(training, "drop_groups", pool)
    monkeypatch.setattr(training, "training_groups", mixed)
    monkeypatch.setattr(training, "select_lowered", select)
    groups = training.varied_drop_groups(11700000, 12)
    assert pool.call_args_list == [
        call(11700000 + i * 364, 312, drop) for i, drop in enumerate(training.DROPS)
    ]
    mixed.assert_called_once_with(11702184, 12)
    assert groups["ball"] == [1]
    assert len(groups["vertical"]) == 288
    assert len(groups["lowered"]) == 1728


def test_vertical_selection():
    import pytest
    from lowered_training import select_lowered

    with pytest.raises(ValueError, match="distance 0"):
        select_lowered({}, 1, distances=(0,))


def test_train_drops(tmp_path, monkeypatch):
    from unittest.mock import call
    import pytest
    import torch
    import train_diagonal as training
    import train_drops as drops_training

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "rough_lowered.pt"
    output = tmp_path / "rough_drops.pt"
    torch.save(training.create_rough_policy().state_dict(), source)
    previous = source.read_bytes()
    validation = {"vertical": [1], "lowered": [2]}
    examples = {"vertical": [3], "lowered": [4], "diagonal": [5]}
    groups = Mock(side_effect=[validation, examples])
    chosen = training.create_rough_policy().state_dict()
    fit = Mock(return_value=(chosen, 80, 2))
    scores = {"vertical": 1, "lowered": 1}
    monkeypatch.setattr(drops_training, "varied_drop_groups", groups)
    monkeypatch.setattr(training, "train", fit)
    monkeypatch.setattr(training, "group_hits", Mock(return_value=scores))

    assert drops_training.train_drops(output) == (80, scores)
    assert groups.call_args_list == [call(11800000, 4), call(11700000, 12)]
    assert fit.call_args.args[1:] == ([3, 4, 5], [1, 2])
    saved = training.load_weights(training.create_rough_policy(), output)
    for name, value in saved.state_dict().items():
        assert torch.equal(value, chosen[name])
    assert source.read_bytes() == previous
    with pytest.raises(FileExistsError):
        drops_training.train_drops(output)
    fit.assert_called_once()
