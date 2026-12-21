import pytest

from mechanics import mechanism_example, mechanism_level
from physics import WIDTH, Level, Platform, can_place, simulate
from policy import decode_move, encode_shot
from training_levels import mirror_level


@pytest.mark.parametrize("surface, material", [
    ("soft", None),
    ("spring", None),
    ("combo", None),
    ("combo", "ice"),
    ("combo", "rough"),
    ("combo", "soft"),
])
def test_example_matches_playable_level(surface, material):
    for seed in range(5000000, 5000005):
        level, move = mechanism_example(seed, surface, material)
        assert level == mechanism_level(seed, surface, material)
        assert can_place(level, move)
        assert simulate(level, move).hit
        assert mechanism_example(seed, surface, material) == (level, move)


@pytest.mark.parametrize("material", ["ice", "rough", "soft"])
def test_example_action_roundtrip(material):
    level, move = mechanism_example(5000042, "combo", material)
    action = encode_shot(level, move)
    decoded = decode_move(level, action)
    assert decoded.x == pytest.approx(move.x)
    assert decoded.y == pytest.approx(move.y)
    assert decoded.angle == pytest.approx(move.angle)
    assert simulate(level, decoded).hit


def test_mirrored_actions_match():
    level = Level(walls=())
    move = Platform(172, 180, -22)
    reflected = Platform(WIDTH - move.x, move.y, -move.angle)
    action = encode_shot(level, move)
    assert encode_shot(mirror_level(level), reflected) == pytest.approx(action)
    assert decode_move(mirror_level(level), action).x == pytest.approx(reflected.x)


@pytest.mark.parametrize("move", [
    Platform(150, 100, 60),
    Platform(150, 5, 0),
    Platform(220, 100, 0),
])
def test_unrepresentable_action(move):
    with pytest.raises(ValueError):
        encode_shot(Level(walls=()), move)


def test_example_batch():
    from train_examples import example_batch

    levels, actions = example_batch(5100000, 6)
    assert actions.shape == (6, 3)
    assert [level.walls[0].surface for level in levels] == [
        "rough", "ice", "rough", "soft", "rough", "soft"]
    for level, action in zip(levels, actions.tolist()):
        assert simulate(level, decode_move(level, action)).hit


def test_training_step_preserves_teacher():
    from copy import deepcopy
    import torch
    from policy import create_policy
    from train_examples import training_step

    teacher = create_policy().eval()
    policy = deepcopy(teacher).train()
    original = deepcopy(teacher.state_dict())
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.00005)
    loss = training_step(policy, teacher, optimizer, 5100000, size=4)
    assert 0 < loss < float("inf")
    assert all(p.grad is None for p in teacher.parameters())
    assert all(torch.equal(value, original[key]) for key, value in teacher.state_dict().items())
    assert any(not torch.equal(value, original[key]) for key, value in policy.state_dict().items())


@pytest.mark.parametrize("scores, expected", [([3, 5, 4], (2, 5)), ([5, 5, 4], (0, 5))])
def test_example_selection(tmp_path, monkeypatch, scores, expected):
    import torch
    import train_examples as training

    teacher = torch.nn.Linear(1, 1, bias=False)
    teacher.weight.data.zero_()
    output = tmp_path / "weights.pt"
    hits = iter(scores)
    monkeypatch.setattr(training, "evaluate_policy", lambda *args: next(hits))

    def advance(policy, *args):
        with torch.no_grad():
            policy.weight.add_(1)

    monkeypatch.setattr(training, "training_step", advance)
    assert training.train_examples(teacher, [None], output, 3, 2) == expected
    assert torch.load(output, weights_only=True)["weight"].item() == expected[0]
    with pytest.raises(FileExistsError):
        training.train_examples(teacher, [None], output)
