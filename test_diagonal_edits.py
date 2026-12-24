import pytest

from compare_refined import rough_levels
from diagonal_edits import OFFSETS, diagonal_groups
from rough_policy import rough_features


def test_diagonal_offsets():
    originals = rough_levels(9910000, 72)
    groups = diagonal_groups(9910000, 72)
    assert set(groups) == set(OFFSETS)
    for (dx, dy), levels in groups.items():
        assert len(levels) == 2
        assert sum(level.ball[0] < level.target[0] for level in levels) == 1
        for level in levels:
            before = next(item for item in originals if item.walls == level.walls)
            x, y = before.ball
            assert level.ball == (x + dx, y + dy)
            assert level.target == before.target
            assert rough_features(level) is not None


@pytest.mark.parametrize("count", [-72, 0, 36, 73])
def test_incomplete_diagonal_groups(count):
    with pytest.raises(ValueError):
        diagonal_groups(9910000, count)


def test_balanced_directions(monkeypatch):
    from types import SimpleNamespace
    import diagonal_training as training

    right = SimpleNamespace(ball=(1, 0), target=(5, 0))
    left = SimpleNamespace(ball=(5, 0), target=(1, 0))
    invalid = SimpleNamespace(ball=(3, 0), target=(5, 0))
    monkeypatch.setattr(training, "rough_features", lambda x: None if x is invalid else [1])
    groups = {offset: [invalid, right, right, left] for offset in OFFSETS}
    assert training.balanced_diagonals(groups, 1) == [right, left] * len(OFFSETS)
    with pytest.raises(ValueError, match="Too few"):
        training.balanced_diagonals(groups, 2)


def test_diagonal_training_split(monkeypatch):
    from unittest.mock import Mock
    import diagonal_training as training

    combined = Mock(return_value={"combined": [1]})
    pool = Mock(return_value={})
    select = Mock(return_value=[2])
    monkeypatch.setattr(training, "combined_groups", combined)
    monkeypatch.setattr(training, "diagonal_groups", pool)
    monkeypatch.setattr(training, "balanced_diagonals", select)
    assert training.training_groups(10000000, 24) == {"combined": [1], "diagonal": [2]}
    combined.assert_called_once_with(10000000, 216)
    pool.assert_called_once_with(10001728, 1872)
    select.assert_called_once_with({}, 24)
    with pytest.raises(ValueError):
        training.training_groups(10000000, 0)


def test_train_diagonal(tmp_path, monkeypatch):
    from unittest.mock import Mock, call
    import torch
    import train_diagonal as training

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "rough_precision.pt"
    output = tmp_path / "rough_diagonal.pt"
    torch.save(training.create_rough_policy().state_dict(), source)
    previous = source.read_bytes()
    groups = Mock(side_effect=[{"diagonal": [1]}, {"diagonal": [2], "ball": [3]}])
    weights = training.create_rough_policy().state_dict()
    fit = Mock(return_value=(weights, 80, 1))
    scores = {"diagonal": 1}
    monkeypatch.setattr(training, "training_groups", groups)
    monkeypatch.setattr(training, "train", fit)
    monkeypatch.setattr(training, "group_hits", Mock(return_value=scores))

    assert training.train_diagonal(output) == (80, scores)
    assert groups.call_args_list == [call(10100000, 8), call(10000000, 24)]
    assert fit.call_args.args[1:] == ([2, 3], [1])
    assert fit.call_args.kwargs == {"steps": 480, "lr": 0.00007, "noise_scale": 0.7}
    saved = training.load_weights(training.create_rough_policy(), output)
    for key, value in saved.state_dict().items():
        assert torch.equal(value, weights[key])
    assert source.read_bytes() == previous
    with pytest.raises(FileExistsError):
        training.train_diagonal(output)
    fit.assert_called_once()


def test_compare_offsets(monkeypatch, capsys):
    from unittest.mock import Mock
    import compare_diagonal as comparison

    groups = {
        (-10, 25): [0, 3],
        (-10, -40): [1, 1, 2],
        (40, 25): [2],
    }
    paired = Mock(side_effect=lambda old, new, levels: [levels.count(i) for i in range(4)])
    monkeypatch.setattr(comparison, "paired_counts", paired)
    by_x, by_y, total = comparison.compare_offsets("old", "new", groups)
    assert paired.call_count == len(groups)
    assert by_x == {-10: [1, 2, 1, 1], 40: [0, 0, 1, 0]}
    assert by_y == {-40: [0, 2, 1, 0], 25: [1, 0, 1, 1]}
    assert total == [1, 2, 2, 1]
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("dx -10 levels 5 Precision 2 Diagonal 3")
    assert lines[2].startswith("dy -40 levels 3 Precision 1 Diagonal 2")
    assert lines[-1].startswith("All diagonals levels 6 Precision 3 Diagonal 3")


def test_lowered_direction(monkeypatch):
    from dataclasses import replace
    import lowered_ball as lowered
    from training_levels import mirror_level

    level = rough_levels(10510000, 1)[0]
    mirrored = mirror_level(level)
    monkeypatch.setattr(lowered, "rough_levels", lambda start, count: [level, mirrored] * 6)
    groups = lowered.lowered_groups(10510000, 12)
    assert set(groups) == set(lowered.DISTANCES)
    for distance, levels in groups.items():
        for before, after in zip([level, mirrored], levels, strict=True):
            direction = 1 if before.target[0] > before.ball[0] else -1
            assert after.ball == (before.ball[0] + distance * direction, before.ball[1] - 40)

    def reverse_shift(scene, name, amount):
        return replace(scene, ball=(scene.ball[0], scene.ball[1] - amount))

    monkeypatch.setattr(lowered, "apply_edit", reverse_shift)
    assert lowered.lowered_groups(10510000, 12) == {}
    with pytest.raises(ValueError):
        lowered.lowered_groups(10510000, 11)


def test_intermediate_groups(monkeypatch):
    from unittest.mock import Mock
    import intermediate_shifts as shifts
    from diagonal_edits import DISTANCES

    assert set(shifts.INTERMEDIATE).isdisjoint(DISTANCES)
    assert len(set(shifts.OFFSETS)) == 64
    generate = Mock(return_value={})
    monkeypatch.setattr(shifts, "diagonal_groups", generate)
    assert shifts.intermediate_groups(10600000, 40) == {}
    generate.assert_called_once_with(10600000, 5120, offsets=shifts.OFFSETS)


def test_custom_diagonal_offsets():
    offsets = [(15, -21), (-36, 30)]
    groups = diagonal_groups(10610000, 8, offsets=offsets)
    assert set(groups) == set(offsets)
    assert all(len(levels) == 4 for levels in groups.values())
    with pytest.raises(ValueError, match="blocks of 4"):
        diagonal_groups(10610000, 6, offsets=offsets)


@pytest.mark.parametrize("offsets", [[], [(0, 10)], [(10, 0)]])
def test_invalid_diagonal_offsets(offsets):
    with pytest.raises(ValueError, match="diagonal offsets"):
        diagonal_groups(10610000, 2, offsets=offsets)


def test_away_groups(monkeypatch):
    from unittest.mock import Mock, call
    import away_shifts as away

    generate = Mock(return_value={-40: [1, 2], 40: [3]})
    monkeypatch.setattr(away, "lowered_groups", generate)
    groups = away.away_groups(10700000, 2)
    assert groups == {(-40, dy): [1, 2] for dy in away.AWAY}
    assert generate.call_args_list == [
        call(10700000 + i * 28, 28, away.AWAY, -dy)
        for i, dy in enumerate(away.AWAY)
    ]
    with pytest.raises(ValueError):
        away.away_groups(10700000, 0)


@pytest.mark.parametrize("distances, drop", [((), 10), ((0,), 40), ((-10,), -25)])
def test_invalid_lowered_offsets(distances, drop):
    from lowered_ball import lowered_groups

    with pytest.raises(ValueError):
        lowered_groups(10710000, 12, distances, drop)


@pytest.mark.parametrize("dx, dy", [(-25, 40), (25, 40), (-25, -40), (25, -40)])
def test_diagonal_groups_use_actual_corner_shift(monkeypatch, dx, dy):
    import diagonal_edits as edits
    from physics import BALL_RADIUS, HEIGHT, WIDTH, Level

    x = BALL_RADIUS if dx < 0 else WIDTH - BALL_RADIUS
    y = BALL_RADIUS if dy < 0 else HEIGHT - BALL_RADIUS
    corner = Level(ball=(x, y), walls=())
    middle = Level(ball=(300, 400), walls=())
    monkeypatch.setattr(edits, "rough_levels", lambda start, count: [corner, middle])

    groups = edits.diagonal_groups(0, 2, offsets=[(dx, dy)])
    assert set(groups) == {(-dx, -dy), (dx, dy)}
    assert groups[-dx, -dy][0].ball == (x - dx, y - dy)
    assert groups[dx, dy][0].ball == (300 + dx, 400 + dy)
    assert corner.ball == (x, y)


def test_diagonal_groups_merge_reversed_shifts(monkeypatch):
    import diagonal_edits as edits
    from physics import BALL_RADIUS, HEIGHT, Level

    high = Level(ball=(150, HEIGHT - BALL_RADIUS), walls=())
    low = Level(ball=(150, 300), walls=())
    levels = [high, high, low, low]
    monkeypatch.setattr(edits, "rough_levels", lambda start, count: levels)
    groups = edits.diagonal_groups(0, 4, offsets=[(10, 40), (10, -40)])

    assert set(groups) == {(10, -40)}
    moved = groups[10, -40]
    assert len(moved) == len(levels)
    for before, after in zip(levels, moved, strict=True):
        assert after.ball == (160, before.ball[1] - 40)
