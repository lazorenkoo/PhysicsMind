from unittest.mock import Mock

import torch

from physics import Level, Wall, can_place
from policy import create_policy, decode_move, observations, propose_move


def test_policy_batch():
    levels = [Level(walls=()), Level(walls=(Wall((300, 30), (500, 60), "ice"),))]
    policy = create_policy()
    actions = policy(observations(levels))
    assert actions.shape == (2, 3)
    assert torch.isfinite(actions).all()
    actions.sum().backward()
    assert policy[0].weight.grad.abs().sum() > 0


def test_single_proposal():
    policy = Mock(return_value=torch.tensor([[0.1, -0.5, -0.4]]))
    level = Level()
    move = propose_move(policy, level)
    policy.assert_called_once()
    assert can_place(level, move)
    assert move.x > level.ball[0] and -60 < move.angle < 0
    assert decode_move(Level(ball=(150, 20)), [0, 0, 0]) is None
    blocked = Level(walls=(Wall((150, 0), (150, 400)),))
    assert decode_move(blocked, [0, 0, 0]) is None


def test_policy_training():
    from train_policy import train_policy, reward
    torch.manual_seed(42)
    model = create_policy()
    before = model[-1].weight.detach().clone()
    scores = train_policy(model, steps=2, batch_size=8)
    assert len(scores) == 2
    assert all(-1 <= score <= 2 for score in scores)
    assert not torch.equal(before, model[-1].weight)
    assert reward(Level(), None) == -1
