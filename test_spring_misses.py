from unittest.mock import Mock, call

import spring_misses as misses


def test_recoverable_misses(monkeypatch):
    outcomes = Mock(side_effect=["hit", "miss after spring", "invalid",
                                 "slope without launch", "miss after spring"])
    previous_hit = Mock(side_effect=[True, False])
    monkeypatch.setattr(misses, "shot_outcome", outcomes)
    monkeypatch.setattr(misses, "hit", previous_hit)
    levels = list(range(5))
    assert misses.recoverable_misses("new", "old", levels) == [1]
    assert previous_hit.call_args_list == [call("old", 1), call("old", 4)]
    assert outcomes.call_args_list == [call("new", i) for i in levels]


def test_spring_training_preserves_groups(monkeypatch):
    groups = {"combined": [1, 2, 3], "unchanged": [4, 5]}
    recovered = Mock(side_effect=[[2], []])
    monkeypatch.setattr(misses, "recoverable_misses", recovered)
    training = misses.spring_training("new", "old", groups)
    assert training == [1, 2, 3, 4, 5, 2]
    assert groups == {"combined": [1, 2, 3], "unchanged": [4, 5]}
    assert recovered.call_count == 2
