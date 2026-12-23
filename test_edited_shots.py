import pytest

from compare_edits import apply_edit, edited_groups
from compare_refined import rough_levels
from rough_policy import rough_features


def test_edit_sizes_in_both_directions():
    groups = edited_groups(7000000, 8, distances=(10, 30), spring_steps=(1, 2))
    for index, name in enumerate(("target", "spring", "ball")):
        originals = rough_levels(7000000 + 8 * index, 8)
        for i, (before, after) in enumerate(zip(originals, groups[name], strict=True)):
            assert rough_features(after) is not None
            if name == "spring":
                difference = after.walls[1].spring_height - before.walls[1].spring_height
                assert difference == (20 if i < 4 else 40) * (1 if i % 4 < 2 else -1)
            else:
                difference = getattr(after, name)[1] - getattr(before, name)[1]
                assert abs(difference) == (10 if i < 4 else 30)


def test_invalid_edits():
    level = rough_levels(7000000, 1)[0]
    with pytest.raises(ValueError, match="Unknown edit"):
        apply_edit(level, "missing", 20)
    with pytest.raises(ValueError, match="Cannot change"):
        apply_edit(level, "target", 1000)
    with pytest.raises(ValueError, match="positive"):
        edited_groups(7000000, 1, distances=())


def test_mixed_groups():
    from train_edits import flatten, mixed_groups

    groups = mixed_groups(7000100, 4)
    assert list(groups) == ["target", "spring", "ball", "unchanged"]
    assert groups["unchanged"] == rough_levels(7000112, 4)
    assert len(set(flatten(groups))) == 16
    for levels in groups.values():
        assert sum(level.ball[0] < level.target[0] for level in levels) == 2
    with pytest.raises(ValueError):
        mixed_groups(7000100, 0)


def test_group_counts_match_total():
    from rough_policy import create_rough_policy
    from train_edits import flatten, group_hits, mixed_groups
    from train_rough import count_hits

    groups = mixed_groups(7000200, 2)
    model = create_rough_policy().eval()
    scores = group_hits(model, groups)
    assert scores.keys() == groups.keys()
    assert sum(scores.values()) == count_hits(model, flatten(groups))


def test_train_edits_saves_selected_weights(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import torch
    import train_edits as training
    from policy import load_weights
    from rough_policy import create_rough_policy

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "rough_refined.pt"
    output = tmp_path / "rough_edits.pt"
    torch.save(create_rough_policy().state_dict(), source)
    previous = source.read_bytes()
    groups = Mock(side_effect=[{"ball": [1], "unchanged": [2]}, {"ball": [3], "unchanged": [4]}])
    monkeypatch.setattr(training, "mixed_groups", groups)
    scores = {"ball": 1, "unchanged": 1}
    monkeypatch.setattr(training, "group_hits", Mock(return_value=scores))
    weights = create_rough_policy().state_dict()
    fit = Mock(return_value=(weights, 40, 2))
    monkeypatch.setattr(training, "train", fit)
    assert training.train_edits(output) == (40, scores)
    assert fit.call_args.args[1:] == ([1, 2], [3, 4])
    assert [call.args for call in groups.call_args_list] == [(7100000, 480), (7200000, 144)]
    saved = load_weights(create_rough_policy(), output)
    assert all(torch.equal(value, weights[key]) for key, value in saved.state_dict().items())
    assert source.read_bytes() == previous
    with pytest.raises(FileExistsError):
        training.train_edits(output)
    fit.assert_called_once()


def test_actual_edit_distances():
    groups = edited_groups(7000100, 4, distances=(40,), by_change=True)
    assert sum(map(len, groups.values())) == 12
    assert set(groups) == {(name, sign * distance) for sign in (-1, 1)
                           for name, distance in (("spring", 20), ("target", 40), ("ball", 40))}


def test_height_limits():
    import torch
    from edit_diagnostics import height_groups, limit_height
    from physics import Level

    levels = [Level(ball=(150, y)) for y in (410, 450, 550, 590)]
    assert height_groups(levels) == {"low": levels[:1], "normal": levels[1:3], "high": levels[3:]}
    inputs = torch.tensor([[-1.8, 2.0], [1.8, -2.0]])
    limited = limit_height(inputs)
    assert limited.tolist() == [[-1, 2], [1, -2]]
    assert inputs[0, 0] < -1


def test_ball_training_groups():
    from train_edits import ball_groups, flatten

    groups = ball_groups(7000400, 4)
    assert {name: len(levels) for name, levels in groups.items()} == {
        "target": 4, "spring": 4, "ball": 16, "unchanged": 8}
    assert len(set(flatten(groups))) == 32
    assert all(rough_features(level) is not None for level in flatten(groups))
    originals = rough_levels(7000420, 12)
    changes = [after.ball[1] - before.ball[1]
               for before, after in zip(originals, groups["ball"][4:], strict=True)]
    assert changes == [10, 10, -10, -10, 25, 25, -25, -25, 40, 40, -40, -40]


def test_paired_edit_totals(monkeypatch, capsys):
    from unittest.mock import Mock
    import compare_ball

    groups = {"target": [1], "spring": [2], "ball": [3], "unchanged": [4]}
    counts = Mock(side_effect=[
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [1, 0, 0, 0],
        [0, 0, 0, 1],
    ])
    monkeypatch.setattr(compare_ball, "paired_counts", counts)
    edited, unchanged = compare_ball.compare_edits("old", "new", groups)
    assert edited == [1, 1, 1, 0]
    assert unchanged == [0, 0, 0, 1]
    assert [call.args for call in counts.call_args_list] == [
        ("old", "new", levels) for levels in groups.values()]
    output = capsys.readouterr().out
    assert "Edited levels 3 Refined 1 Ball 1" in output
    assert "Overall levels 4 Refined 2 Ball 2" in output


def test_horizontal_boundary():
    from compare_shifts import shift_x
    from physics import Level

    level = Level(ball=(15, 450), walls=())
    assert shift_x(level, "ball", -25).ball == (40, 450)
    with pytest.raises(ValueError):
        shift_x(level, "ball", 1000)


def test_combined_changes():
    from compare_shifts import shifted_groups

    groups = shifted_groups(7000500, 4)
    for index, name in enumerate(("ball", "target", "combined")):
        originals = rough_levels(7000500 + index * 4, 4)
        for before, after in zip(originals, groups[name], strict=True):
            obj = "target" if name == "target" else "ball"
            assert abs(getattr(before, obj)[0] - getattr(after, obj)[0]) == 10
            assert after.ball[1] == before.ball[1]
            assert rough_features(after) is not None
            if name == "combined":
                assert abs(after.target[1] - before.target[1]) == 25
                assert abs(after.walls[1].spring_height - before.walls[1].spring_height) == 20
            else:
                assert after.walls == before.walls


@pytest.mark.parametrize("name", ["ball", "target", "combined"])
def test_confirmed_edits(name):
    from compare_confirmed import confirmed_levels
    from compare_shifts import shifted_groups
    from mechanics import mechanism_example
    from physics import WIDTH, Platform, can_place, simulate

    start = 7610000
    count = 12
    offset = ("ball", "target", "combined").index(name) * count
    expected = []
    for i, level in enumerate(shifted_groups(start, count)[name]):
        _, move = mechanism_example(start + offset + i, "combo", "rough")
        if i % 2:
            move = Platform(WIDTH - move.x, move.y, -move.angle)
        if can_place(level, move) and simulate(level, move).hit:
            expected.append(level)
    assert confirmed_levels(start + offset, count, name) == expected


def test_ball_command(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import torch
    import train_edits as training

    monkeypatch.chdir(tmp_path)
    weights = training.create_rough_policy().state_dict()
    torch.save(weights, "rough_refined.pt")
    examples = Mock(return_value={"ball": [1, 2], "unchanged": [3]})
    validation = Mock(return_value={"ball": [4]})
    fit = Mock(return_value=(weights, 0, 0))
    monkeypatch.setattr(training, "ball_groups", examples)
    monkeypatch.setattr(training, "mixed_groups", validation)
    monkeypatch.setattr(training, "train", fit)
    monkeypatch.setattr(training, "group_hits", Mock(return_value={"ball": 0}))

    training.main(["--ball"])
    examples.assert_called_once_with(7110000, 384)
    validation.assert_called_once_with(7200000, 144)
    assert fit.call_args.args[1:] == ([1, 2, 3], [4])
    assert fit.call_args.kwargs == {"steps": 600, "lr": 0.00015, "noise_scale": 1.0}
    assert not (tmp_path / "rough_edits.pt").exists()
    output = tmp_path / "rough_ball.pt"
    previous = output.read_bytes()
    with pytest.raises(FileExistsError):
        training.main(["--ball"])
    assert output.read_bytes() == previous
    fit.assert_called_once()


def test_repeat_ball_training(monkeypatch):
    import torch
    import reinforce_rough
    from train_edits import ball_groups, create_rough_policy, flatten, mixed_groups

    model = create_rough_policy().eval()
    levels = flatten(ball_groups(7620000, 2))
    validation = flatten(mixed_groups(7630000, 2))
    updates = []
    update = reinforce_rough.update

    def record_update(network, optimizer, batch, scale):
        update(network, optimizer, batch, scale)
        updates.append(torch.cat([p.detach().flatten() for p in network.parameters()]))

    monkeypatch.setattr(reinforce_rough, "update", record_update)
    with torch.random.fork_rng(devices=[]):
        first = reinforce_rough.train(model, levels, validation, steps=3)
        torch.rand(100)
        second = reinforce_rough.train(model, levels, validation, steps=3)

    assert len(updates) == 6
    assert not torch.equal(updates[0], updates[2])
    for i in range(3):
        assert torch.equal(updates[i], updates[i + 3])
    assert first[1:] == second[1:]
    for key, value in first[0].items():
        assert torch.equal(value, second[0][key])
