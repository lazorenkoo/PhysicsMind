from unittest.mock import Mock, call

import pytest

import spring_misses as misses


def test_recoverable_misses(monkeypatch):
    outcomes = Mock(side_effect=["hit", "miss after spring", "invalid",
                                 "slope without launch", "miss after spring"])
    previous_hit = Mock(side_effect=[True, False])
    monkeypatch.setattr(misses, "shot_outcome", outcomes)
    monkeypatch.setattr(misses, "hit", previous_hit)
    levels = list(range(5))
    assert misses.recoverable_misses("new", "old", levels) == [1]
    assert previous_hit.call_args_list == [call("old", 1), call("old", 4)]
    assert outcomes.call_args_list == [call("new", i) for i in levels]


def test_spring_training_preserves_groups(monkeypatch):
    groups = {"combined": [1, 2, 3], "unchanged": [4, 5]}
    recovered = Mock(side_effect=[[2], []])
    monkeypatch.setattr(misses, "recoverable_misses", recovered)
    training = misses.spring_training("new", "old", groups)
    assert training == [1, 2, 3, 4, 5, 2]
    assert groups == {"combined": [1, 2, 3], "unchanged": [4, 5]}
    assert recovered.call_count == 2


def test_train_recovery(tmp_path, monkeypatch):
    import torch
    import train_recovery as training

    output = tmp_path / "rough_recovery.pt"
    current, previous = Mock(), Mock()
    load = Mock(side_effect=[current, previous])
    groups = Mock(side_effect=[{"spring": [1, 2]}, {"ball": [3]}])
    select = Mock(return_value=[1, 2, 1])
    state = training.create_rough_policy().state_dict()
    fit = Mock(return_value=(state, 120, 1))
    monkeypatch.setattr(training, "load_rough_policy", load)
    monkeypatch.setattr(training, "combined_groups", groups)
    monkeypatch.setattr(training, "spring_training", select)
    monkeypatch.setattr(training, "train", fit)
    monkeypatch.setattr(training, "group_hits", Mock(return_value={"ball": 1}))

    assert training.train_recovery(output) == (120, {"ball": 1})
    assert load.call_args_list == [call("rough_combined.pt", "varied_policy.pt"),
                                   call("rough_ball.pt", "varied_policy.pt")]
    assert groups.call_args_list == [call(8500000, 384), call(8600000, 128)]
    select.assert_called_once_with(current, previous, {"spring": [1, 2]})
    fit.assert_called_once_with(current.specialist, [1, 2, 1], [3],
                                steps=400, lr=0.00007, noise_scale=0.7)
    saved = torch.load(output, weights_only=True)
    assert all(torch.equal(value, saved[key]) for key, value in state.items())
    with pytest.raises(FileExistsError):
        training.train_recovery(output)
    fit.assert_called_once()


def test_recovery_totals(monkeypatch, capsys):
    import compare_combined
    from compare_recovery import compare_recovery

    groups = {
        "target": [0, 3],
        "spring": [1, 1],
        "ball": [2, 3],
        "combined": [0, 1, 3, 3],
        "unchanged": [2, 2],
    }

    def counts(reference, candidate, levels):
        assert reference == "old"
        assert candidate == "new"
        return [levels.count(i) for i in range(4)]

    monkeypatch.setattr(compare_combined, "paired_counts", counts)
    edited, total = compare_recovery("old", "new", groups)
    assert edited == [2, 3, 1, 4]
    assert total == [2, 3, 3, 4]
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("target levels 2 Combined 1 Recovery 1")
    assert lines[-3].startswith("Single edit levels 6 Combined 3 Recovery 4")
    assert lines[-2].startswith("All edits levels 10 Combined 5 Recovery 7")
    assert lines[-1].startswith("Overall levels 12 Combined 7 Recovery 7")
