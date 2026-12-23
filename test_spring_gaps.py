from types import SimpleNamespace
from unittest.mock import Mock

import spring_gaps as gaps
from physics import BALL_RADIUS


def test_gap_uses_whole_ball():
    level = SimpleNamespace(target=(0, 0), target_radius=BALL_RADIUS + 5)
    assert gaps.miss_gap(level, [(20, 0), (3, 4)]) == 0
    assert gaps.miss_gap(level, [(0, 8), (9, 0)]) == 3


def test_spring_gap_buckets(monkeypatch):
    level = SimpleNamespace(target=(0, 0), target_radius=BALL_RADIUS + 5)

    def shot(x, hit=False, launches=1):
        return SimpleNamespace(hit=hit, spring_launches=launches, trajectory=[(x, 0)])

    results = [shot(15), shot(35), shot(36), shot(5, hit=True), shot(8, launches=0)]
    predict = Mock(side_effect=[None, 1, 2, 3, 4, 5])
    monkeypatch.setattr(gaps, "propose_move", predict)
    monkeypatch.setattr(gaps, "simulate", Mock(side_effect=results))
    counts = gaps.spring_gaps(None, [level] * 6)
    assert counts == {"within 10": 1, "10 to 30": 1, "over 30": 1}
    assert predict.call_count == 6


def test_repeat_close(monkeypatch):
    import train_precision as training

    gap = Mock(side_effect=[None, 0, 0.1, 10, 10.1])
    monkeypatch.setattr(training, "spring_gap", gap)
    levels = [1, 2, 3, 4, 5]
    assert training.repeat_close(None, levels) == [1, 2, 3, 4, 5, 3, 4]
    assert levels == [1, 2, 3, 4, 5]
    assert gap.call_count == len(levels)


def test_precision_keeps_weights(tmp_path):
    import pytest
    from train_precision import train_precision

    output = tmp_path / "rough_precision.pt"
    output.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        train_precision(output)
    assert output.read_bytes() == b"existing"


def test_precision_comparison(monkeypatch, capsys):
    from collections import Counter
    import compare_precision as comparison

    spring = "miss after spring"
    groups = {
        "target": [(spring, "hit")],
        "spring": [("hit", spring)],
        "ball": [("invalid", "hit")],
        "combined": [(spring, "hit"), ("hit", "hit"), (spring, spring)],
        "unchanged": [("hit", "hit")],
    }

    def transitions(old, new, levels):
        assert (old, new) == ("old", "new")
        return Counter(levels)

    monkeypatch.setattr(comparison, "transitions", transitions)
    counts = comparison.compare_precision("old", "new", groups)
    assert counts == [1, 3, 1, 2]
    output = capsys.readouterr().out
    assert "Single edit levels 3 Recovery 1 Precision 2" in output
    assert "All edits levels 6 Recovery 2 Precision 4" in output
    assert "Overall levels 7 Recovery 3 Precision 5" in output
    assert output.endswith("Spring misses 3 2 recovered 2 lost 1\n")
