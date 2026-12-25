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
