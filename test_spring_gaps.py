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
