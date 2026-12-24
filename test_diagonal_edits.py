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
