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


def test_target_heights():
    from compare_heights import vertical_shifts
    from compare_refined import rough_levels

    originals = rough_levels(8910000, 12)
    groups = vertical_shifts(8910000, 12, "target")
    assert sum(map(len, groups.values())) == 12
    for delta, levels in groups.items():
        assert abs(delta) in (10, 25, 40)
        for level in levels:
            before = next(item for item in originals if item.walls == level.walls)
            assert level.ball == before.ball
            assert level.target[1] - before.target[1] == pytest.approx(delta)


def test_target_misses(monkeypatch, capsys):
    import compare_targets as comparison

    outcomes = Mock(side_effect=["hit", "hit", "miss after spring", "hit",
                                 "hit", "invalid", "invalid", "miss after spring"])
    monkeypatch.setattr(comparison, "shot_outcome", outcomes)
    groups = {-25: [1, 2], 25: [3, 4]}
    counts, misses = comparison.compare_targets("old", "new", groups)
    assert counts == [1, 1, 1, 1]
    assert misses == [1, 1]
    assert "All targets levels 4 Combined 2 Recovery 2" in capsys.readouterr().out


def test_recovery_transitions(monkeypatch, capsys):
    import recovery_outcomes as recovery

    spring = "miss after spring"
    outcomes = Mock(side_effect=[spring, "hit", spring, "hit", "hit", spring,
                                 spring, "invalid", "hit", "hit", spring, spring])
    monkeypatch.setattr(recovery, "shot_outcome", outcomes)
    changes = recovery.transitions("old", "new", range(6))
    assert changes[spring, "hit"] == 2
    assert changes["hit", spring] == 1
    assert changes.total() == 6
    assert recovery.summarize("sample", changes) == [2, 2, 1, 1]
    output = capsys.readouterr().out
    assert "sample levels 6 Combined 2 Recovery 3" in output
    assert "Spring misses 4 2 recovered 2 lost 1" in output


def test_empty_transitions():
    import recovery_outcomes as recovery

    changes = recovery.transitions(None, None, [])
    assert recovery.summarize("empty", changes) == [0, 0, 0, 0]


def test_raised_targets(monkeypatch):
    from dataclasses import replace
    import raised_targets as raised

    first, second = raised.rough_levels(9110000, 2)
    first = replace(first, walls=first.walls[::-1])
    higher = replace(first, target=(first.target[0], first.target[1] + 25))
    lower = replace(second, target=(second.target[0], second.target[1] - 25))
    edit = Mock(side_effect=[higher, lower])
    monkeypatch.setattr(raised, "apply_edit", edit)
    groups = raised.raised_targets([first, second])
    assert groups == {first.walls[0].spring_height: [higher]}
    assert edit.call_args_list == [call(first, "target", 25), call(second, "target", 25)]


def test_spring_height_totals(monkeypatch, capsys):
    from collections import Counter
    import raised_targets as raised

    groups = {200: [1], 160: [2, 3]}
    monkeypatch.setattr(raised, "raised_targets", Mock(return_value=groups))
    changes = [Counter({("hit", "hit"): 2}), Counter({("hit", "miss after spring"): 1})]
    monkeypatch.setattr(raised, "transitions", Mock(side_effect=changes))
    assert raised.compare_springs(None, None, range(4)) == [0, 0, 1, 2]
    output = capsys.readouterr().out
    assert "Excluded 1" in output
    assert "Target +25 levels 3 Combined 3 Recovery 2" in output
