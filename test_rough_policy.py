from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from mechanics import mechanism_level
from physics import Level
from policy import RoughPolicy, create_policy, load_rough_policy, propose_move
from rough_policy import create_rough_policy, rough_features
from training_levels import mirror_level


def test_rough_features():
    level = mechanism_level(5300000, "combo", "rough")
    features = rough_features(level)
    assert len(features) == 11
    assert features == pytest.approx(rough_features(mirror_level(level)))
    assert features == rough_features(replace(level, walls=level.walls[::-1]))
    assert rough_features(replace(level, walls=level.walls[:1])) is None


def test_one_prediction_per_level():
    specialist = Mock(return_value=torch.zeros(1, 3))
    varied = Mock(return_value=torch.zeros(1, 3))
    policy = RoughPolicy(specialist, varied)
    level = mechanism_level(5300000, "combo", "rough")
    move, reason = propose_move(policy, level, explain=True)
    assert move is not None and reason is None
    specialist.assert_called_once()
    varied.assert_not_called()
    propose_move(policy, Level())
    varied.assert_called_once()
    specialist.assert_called_once()


def test_load_rough_policy(tmp_path):
    rough = tmp_path / "rough.pt"
    varied = tmp_path / "varied.pt"
    torch.save(create_policy().state_dict(), varied)
    model = create_rough_policy()
    torch.save(model.state_dict(), rough)
    policy = load_rough_policy(rough, varied)
    assert not any(module.training for module in policy.modules())
    with torch.no_grad():
        model[0].weight.fill_(float("nan"))
    torch.save(model.state_dict(), rough)
    with pytest.raises(ValueError, match="Invalid policy weights"):
        load_rough_policy(rough, varied)


def test_paired_rough_results(monkeypatch):
    import compare_rough

    levels = [Level(), mechanism_level(5500000, "combo", "rough")]
    hit = Mock(side_effect=[True, False, True, False, True, True])
    monkeypatch.setattr(compare_rough, "hit", hit)
    counts, selected = compare_rough.compare_group(levels, "combo", "varied", "rough")
    assert selected == 1
    assert counts["Combo"] == [0, 1, 1, 0]
    assert counts["Varied"] == [0, 0, 1, 1]
    assert [call.args for call in hit.call_args_list] == [
        (name, level) for level in levels for name in ("rough", "combo", "varied")]
