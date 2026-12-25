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


def test_drop_height_comparison(monkeypatch, capsys):
    from unittest.mock import call
    import compare_drop_heights as comparison

    pools = Mock(side_effect=[{0: [1], -10: [2], 10: [3]}, {0: [3], 25: [1, 0]}])
    monkeypatch.setattr(comparison, "drop_groups", pools)

    def counts(reference, candidate, levels):
        assert (reference, candidate) == ("old", "new")
        return [levels.count(i) for i in range(4)]

    monkeypatch.setattr(comparison, "paired_counts", counts)
    vertical, shifted = comparison.compare_drop_heights("old", "new", 100, 12, (30, 55))
    assert pools.call_args_list == [call(100, 12, 30), call(114, 12, 55)]
    assert vertical == [0, 1, 0, 1]
    assert shifted == [1, 1, 1, 1]
    output = capsys.readouterr().out
    assert "Vertical levels 2 Lowered 1 Drops 2" in output
    assert "Shifted levels 4 Lowered 2 Drops 2" in output
    assert "All drops levels 6 Lowered 3 Drops 4" in output


def test_drop_target_comparison(monkeypatch, capsys):
    import check_drop_targets as comparison

    targets = Mock(return_value={25: [1, 3], -25: [0, 1, 2]})
    originals = Mock(return_value=[0, 2, 2, 3, 3])
    monkeypatch.setattr(comparison, "vertical_shifts", targets)
    monkeypatch.setattr(comparison, "rough_levels", originals)

    def counts(reference, candidate, levels):
        assert (reference, candidate) == ("old", "new")
        return [levels.count(i) for i in range(4)]

    monkeypatch.setattr(comparison, "paired_counts", counts)
    shifts, unchanged = comparison.check_targets("old", "new", 12200000, 3600)
    targets.assert_called_once_with(12200000, 3600, "target")
    originals.assert_called_once_with(12203600, 3600)
    assert shifts == [1, 2, 1, 1]
    assert unchanged == [1, 0, 2, 2]
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("Target -25 levels 3 Lowered 1 Drops 1")
    assert lines[2].startswith("Target shifts levels 5 Lowered 2 Drops 3")
    assert lines[3].startswith("Unchanged levels 5 Lowered 4 Drops 2")


def test_intermediate_drop_range():
    from compare_drop_heights import intermediate_drops
    from drop_training import DROPS

    heights = intermediate_drops()
    assert len(heights) == 20
    assert set(heights).isdisjoint(DROPS)
    assert sorted(heights + DROPS) == list(range(30, 56))


def test_intermediate_drop_command(monkeypatch):
    import compare_drop_heights as comparison

    load = Mock(side_effect=["old", "new"])
    compare = Mock()
    monkeypatch.setattr(comparison, "load_rough_policy", load)
    monkeypatch.setattr(comparison, "compare_drop_heights", compare)
    monkeypatch.setattr(comparison.torch, "set_num_threads", Mock())
    monkeypatch.setattr(comparison, "training_groups", Mock(side_effect=AssertionError))
    comparison.main(["--intermediate"])
    compare.assert_called_once_with("old", "new", 12300000, 300,
                                    comparison.intermediate_drops())


def test_invalid_drop_range():
    import pytest
    from compare_drop_heights import compare_drop_heights

    for heights in ((), (0,), (-10, 20), (31, 31)):
        with pytest.raises(ValueError, match="drop heights"):
            compare_drop_heights(None, None, 12300000, 300, heights)


def test_vertical_drop_floor(monkeypatch):
    from physics import BALL_RADIUS, Level

    drop = 45
    exact = Level(ball=(120, BALL_RADIUS + drop), walls=())
    blocked = Level(ball=(160, BALL_RADIUS + drop - 1), walls=())
    horizontal = Level(ball=(200, 300), walls=())
    monkeypatch.setattr(drops, "lowered_groups", Mock(return_value={25: [horizontal]}))
    monkeypatch.setattr(drops, "rough_levels", Mock(return_value=[exact, blocked]))

    groups = drops.drop_groups(1000, 12, drop)
    assert groups[25] == [horizontal]
    assert len(groups[0]) == 1
    assert groups[0][0].ball == (120, BALL_RADIUS)
    assert blocked.ball == (160, BALL_RADIUS + drop - 1)


def test_vertical_drop_blocked_both_ways(monkeypatch):
    from physics import Level, Wall

    walls = (Wall((80, 255), (160, 255)), Wall((80, 345), (160, 345)))
    blocked = Level(ball=(120, 300), walls=walls)
    clear = Level(ball=(240, 300), walls=walls)
    monkeypatch.setattr(drops, "lowered_groups", Mock(return_value={}))
    monkeypatch.setattr(drops, "rough_levels", Mock(return_value=[blocked, clear]))

    groups = drops.drop_groups(1000, 12, 45)
    assert len(groups[0]) == 1
    moved = groups[0][0]
    assert moved.ball == (240, 255)
    assert moved.walls == walls
    assert moved.target == clear.target


def test_vertical_drop_no_valid_destinations(monkeypatch):
    from physics import BALL_RADIUS, Level

    floor = Level(ball=(180, BALL_RADIUS), walls=())
    monkeypatch.setattr(drops, "lowered_groups", Mock(return_value={}))
    monkeypatch.setattr(drops, "rough_levels", Mock(return_value=[floor, floor]))
    assert drops.drop_groups(1000, 12, 55) == {0: []}
