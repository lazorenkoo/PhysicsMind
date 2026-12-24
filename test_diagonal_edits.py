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
