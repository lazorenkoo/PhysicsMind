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
