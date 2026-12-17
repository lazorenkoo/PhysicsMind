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


def test_evaluate_policy():
    from train_policy import evaluate_policy
    from physics import Platform
    from unittest.mock import patch

    moves = [Platform(150, 160, -11), None, Platform(150, 160, 0)]
    with patch("train_policy.propose_move", side_effect=moves) as propose:
        assert evaluate_policy(create_policy(), [Level()] * 3) == 1
        assert propose.call_count == 3


def test_policy_weights(tmp_path):
    path = tmp_path / "shot_policy.pt"
    model = create_policy()
    torch.save(model.state_dict(), path)
    restored = create_policy()
    restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    assert propose_move(restored, Level()) == propose_move(model, Level())


def test_mirrored_observations():
    from training_levels import mirror_level
    walls = (Wall((225, 175), (375, 225), "belt"),
             Wall((550, 170), (490, 260), "reverse belt"),
             Wall((600, 100), (660, 100), "spring"))
    level = Level(walls=walls)
    batch = observations([level, mirror_level(level)])
    torch.testing.assert_close(batch[0], batch[1])


def test_mirrored_actions():
    from training_levels import mirror_level
    from physics import WIDTH, simulate
    level = Level(walls=())
    mirrored = mirror_level(level)
    action = [0.2, -0.5, -0.3]
    right = decode_move(level, action)
    left = decode_move(mirrored, action)
    assert left.x + right.x == WIDTH
    assert left.angle == -right.angle
    assert left.y == right.y
    assert simulate(level, right).hit == simulate(mirrored, left).hit
