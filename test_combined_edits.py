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
