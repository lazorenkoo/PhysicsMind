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


def test_resume_training(tmp_path):
    from train_policy import train_policy
    path = tmp_path / "progress.pt"
    torch.manual_seed(12)
    model = create_policy()
    initial = create_policy()
    initial.load_state_dict(model.state_dict())
    args = dict(steps=4, batch_size=4, seed=83)
    expected = train_policy(model, **args)
    train_policy(initial, checkpoint=path, stop_after=2, **args)
    restored = create_policy()
    actual = train_policy(restored, checkpoint=path, resume=True, **args)
    assert actual == expected
    for a, b in zip(restored.parameters(), model.parameters()):
        torch.testing.assert_close(a, b)


def test_mixed_training_batch():
    from train_policy import training_batch
    levels = training_batch(42, 16, 3)
    assert sum(level.walls is None for level in levels) == 4
    custom = [level for level in levels if level.walls is not None]
    assert {len(level.walls) for level in custom} == {0, 1, 2, 3}
    assert {level.ball[0] < level.target[0] for level in custom} == {True, False}


def test_training_cli(tmp_path, monkeypatch, capsys):
    import pytest
    import train_policy
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train_policy, "training_level", lambda *args: Level(walls=()))
    monkeypatch.setattr(train_policy, "generate_level", lambda seed: Level())
    monkeypatch.setattr(train_policy, "evaluate_policy", lambda *args: 0)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    original = tmp_path / "shot_policy.pt"
    original.write_bytes(b"original")
    args = ["--steps", "2"]
    train_policy.main(args + ["--stop-after", "1"])
    assert not (tmp_path / "mixed_policy.pt").exists()
    with pytest.raises(SystemExit):
        train_policy.main(args)
    train_policy.main(args + ["--resume"])
    state = torch.load("mixed_training.pt", weights_only=True)
    assert len(state["hits"]) == len(state["scores"]) == 2
    assert "Training hits:" in capsys.readouterr().out
    assert original.read_bytes() == b"original"
    assert (tmp_path / "mixed_policy.pt").is_file()


def test_rejected_shot_reason():
    policy = Mock(return_value=torch.zeros(1, 3))
    level = Level(walls=(Wall((150, 0), (150, 400)),))
    move, reason = propose_move(policy, level, explain=True)
    policy.assert_called_once()
    assert move is None and "obstacle" in reason
    low = Level(ball=(150, 20))
    assert "below ball" in propose_move(policy, low, explain=True)[1]
    policy.return_value = torch.full((1, 3), float("nan"))
    assert "network output" in propose_move(policy, level, explain=True)[1]


def test_lift_above_ramp():
    level = Level(walls=(Wall((116, 288), (271, 220)),))
    policy = Mock(return_value=torch.tensor([[1.0739, 0.0426, -0.6342]]))
    move = propose_move(policy, level)
    policy.assert_called_once()
    assert move is not None and can_place(level, move)
    assert move.y > 270


def test_lift_checks_other_obstacles():
    from physics import Platform
    from policy import clear_obstacles
    move = Platform(150, 250, 0)
    floor = Wall((90, 250), (200, 250), width=32)
    level = Level(walls=(floor,))
    lifted = clear_obstacles(level, move)
    assert lifted.x == move.x and lifted.angle == move.angle
    assert 271 < lifted.y < 272
    assert can_place(level, lifted)
    ceiling = Wall((90, 275), (200, 275))
    blocked = Level(walls=(floor, ceiling))
    assert decode_move(blocked, [0, 0, 0]) is None


def test_adjustment_comparison():
    from policy_benchmark import compare_adjustment
    level = Level(walls=(Wall((116, 288), (271, 220)),))
    policy = Mock(return_value=torch.tensor([[1.0739, 0.0426, -0.6342]]))
    before, after = compare_adjustment(policy, [level, Level()])
    assert policy.call_count == 2
    assert before[0] is None and can_place(level, after[0])
    assert before[1] == after[1]


def test_long_ramp_uses_local_height():
    from physics import Platform
    from policy import clear_obstacles
    level = Level(walls=(Wall((50, 220), (750, 430)),))
    move = Platform(150, 250, 0)
    raised = clear_obstacles(level, move)
    assert 280 < raised.y < 300
    assert can_place(level, raised)


def test_lift_does_not_cross_ceiling():
    from physics import Platform
    from policy import clear_obstacles
    ramp = Wall((80, 210), (220, 290))
    move = Platform(150, 250, 0)
    for ceiling in (Wall((90, 275), (120, 275)), Wall((30, 275), (250, 275))):
        assert clear_obstacles(Level(walls=(ramp, ceiling)), move) == move


def test_lift_explanation():
    level = Level(walls=(Wall((80, 250), (220, 250)),))
    policy = Mock(return_value=torch.zeros(1, 3))
    move, note = propose_move(policy, level, explain=True)
    policy.assert_called_once()
    assert move is not None and note.startswith("lift +")


def test_ramp_batch():
    from train_policy import ramp_batch
    levels = ramp_batch(200000, 32)
    assert levels == ramp_batch(200000, 32)
    assert sum(level.walls is None for level in levels) == 8
    for i, level in enumerate(levels):
        if i % 4 >= 2:
            assert len(level.walls) == 1 + (i // 4) % 4


def test_ramp_checkpoint_is_separate(tmp_path):
    import pytest
    from train_policy import train_policy
    path = tmp_path / "ramp.pt"
    model = create_policy()
    train_policy(model, steps=2, batch_size=4, checkpoint=path, ramps=True, stop_after=1)
    with pytest.raises(ValueError):
        train_policy(model, steps=2, batch_size=4, checkpoint=path, resume=True)
    scores = train_policy(model, steps=2, batch_size=4, checkpoint=path, ramps=True, resume=True)
    assert len(scores) == 2


def test_stage_scores():
    from policy_benchmark import score_stages
    from physics import Platform
    from unittest.mock import patch
    hit = Platform(150, 160, -11)
    miss = Platform(150, 160, 0)
    before = [hit, None, miss, None, None]
    after = [hit, hit, miss, miss, None]
    with patch("policy_benchmark.paired_moves", return_value=(before, after)):
        rows = score_stages(None, [Level()] * 5, stages=2)
    assert rows == [(3, 1, 1, 1, 1), (2, 0, 2, 1, 0)]


def test_validation_keeps_best_weights(monkeypatch, tmp_path):
    import pytest
    import validate_ramps
    policy = torch.nn.Linear(1, 1)
    output = tmp_path / "best.pt"
    scores = []

    def advance(model, **kwargs):
        scores.append(0)
        with torch.no_grad():
            model.bias.fill_(len(scores))
        return scores

    monkeypatch.setattr(validate_ramps, "train_policy", advance)
    evaluate = Mock(side_effect=[1, 3, 3, 2])
    monkeypatch.setattr(validate_ramps, "evaluate_policy", evaluate)
    levels = [Level()] * 3
    result = validate_ramps.select_policy(policy, levels, output, steps=3, interval=1)
    assert result == (1, 3)
    assert torch.load(output, weights_only=True)["bias"].item() == 1
    assert policy.bias.item() == 3
    with pytest.raises(FileExistsError):
        validate_ramps.select_policy(policy, levels, output)
