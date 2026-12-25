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


@pytest.fixture
def rough_files(tmp_path):
    original = tmp_path / "rough_policy.pt"
    varied = tmp_path / "varied_policy.pt"
    refined = tmp_path / "rough_refined.pt"
    torch.save(create_policy().state_dict(), varied)
    model = create_rough_policy()
    with torch.no_grad():
        model[-1].bias.fill_(0.1)
        torch.save(model.state_dict(), original)
        model[-1].bias.fill_(0.2)
        torch.save(model.state_dict(), refined)
    return original, varied, refined


def test_prefer_refined(rough_files):
    original, varied, refined = rough_files
    auto = load_rough_policy(original, varied)
    baseline = load_rough_policy(original, varied, prefer_refined=False)
    assert auto.specialist[-1].bias.tolist() == pytest.approx([0.2] * 3)
    assert baseline.specialist[-1].bias.tolist() == pytest.approx([0.1] * 3)
    assert propose_move(auto, Level()) == propose_move(baseline, Level())
    level = mechanism_level(6300000, "combo", "rough")
    explicit = load_rough_policy(refined, varied)
    assert propose_move(auto, level) == propose_move(explicit, level)


@pytest.mark.parametrize("failure", ["missing", "empty", "wrong shape", "nan"])
def test_refined_fallback(rough_files, failure):
    original, varied, refined = rough_files
    if failure == "missing":
        refined.unlink()
    elif failure == "empty":
        refined.write_bytes(b"")
    elif failure == "wrong shape":
        torch.save(create_policy().state_dict(), refined)
    else:
        model = create_rough_policy()
        with torch.no_grad():
            model[-1].bias.fill_(float("nan"))
        torch.save(model.state_dict(), refined)
    auto = load_rough_policy(original, varied)
    assert auto.specialist[-1].bias.tolist() == pytest.approx([0.1] * 3)
    with pytest.raises(ValueError, match="rough_refined.pt"):
        load_rough_policy(refined, varied)


def test_ball_weights_keep_explicit_versions(rough_files):
    original, varied, refined = rough_files
    ball = original.with_name("rough_ball.pt")
    model = create_rough_policy()
    with torch.no_grad():
        model[-1].bias.fill_(0.3)
    torch.save(model.state_dict(), ball)
    auto = load_rough_policy(original, varied)
    previous = load_rough_policy(refined, varied)
    baseline = load_rough_policy(original, varied, prefer_refined=False)
    assert auto.specialist[-1].bias.tolist() == pytest.approx([0.3] * 3)
    assert previous.specialist[-1].bias.tolist() == pytest.approx([0.2] * 3)
    assert baseline.specialist[-1].bias.tolist() == pytest.approx([0.1] * 3)
    assert propose_move(auto, Level()) == propose_move(previous, Level())


@pytest.mark.parametrize("failure", ["empty", "wrong shape", "infinite"])
def test_ball_weight_fallback(rough_files, failure):
    original, varied, refined = rough_files
    ball = original.with_name("rough_ball.pt")
    if failure == "empty":
        ball.write_bytes(b"")
    elif failure == "wrong shape":
        torch.save(create_policy().state_dict(), ball)
    else:
        model = create_rough_policy()
        with torch.no_grad():
            model[-1].bias.fill_(float("inf"))
        torch.save(model.state_dict(), ball)
    auto = load_rough_policy(original, varied)
    assert auto.specialist[-1].bias.tolist() == pytest.approx([0.2] * 3)
    refined.write_bytes(b"")
    fallback = load_rough_policy(original, varied)
    assert fallback.specialist[-1].bias.tolist() == pytest.approx([0.1] * 3)
    with pytest.raises(ValueError, match="rough_ball.pt"):
        load_rough_policy(ball, varied)


@pytest.fixture
def combined_files(rough_files):
    original, varied, refined = rough_files
    ball = original.with_name("rough_ball.pt")
    combined = original.with_name("rough_combined.pt")
    model = create_rough_policy()
    with torch.no_grad():
        model[-1].bias.fill_(0.3)
        torch.save(model.state_dict(), ball)
        model[-1].bias.fill_(0.4)
        torch.save(model.state_dict(), combined)
    return original, varied, refined, ball, combined


def test_prefer_combined(combined_files):
    original, varied, refined, ball, combined = combined_files
    auto = load_rough_policy(original, varied)
    assert auto.specialist[-1].bias.tolist() == pytest.approx([0.4] * 3)
    for path, bias in ((refined, 0.2), (ball, 0.3), (combined, 0.4)):
        explicit = load_rough_policy(path, varied)
        assert explicit.specialist[-1].bias.tolist() == pytest.approx([bias] * 3)
        assert propose_move(auto, Level()) == propose_move(explicit, Level())
    baseline = load_rough_policy(original, varied, prefer_refined=False)
    assert baseline.specialist[-1].bias.tolist() == pytest.approx([0.1] * 3)


@pytest.mark.parametrize("failure", ["empty", "wrong shape", "nan"])
def test_combined_fallback(combined_files, failure):
    original, varied, refined, ball, combined = combined_files
    if failure == "empty":
        combined.write_bytes(b"")
    elif failure == "wrong shape":
        torch.save(create_policy().state_dict(), combined)
    else:
        model = create_rough_policy()
        with torch.no_grad():
            model[0].weight.fill_(float("nan"))
        torch.save(model.state_dict(), combined)
    with pytest.raises(ValueError, match="rough_combined.pt"):
        load_rough_policy(combined, varied)
    for path, bias in ((ball, 0.3), (refined, 0.2)):
        auto = load_rough_policy(original, varied)
        assert auto.specialist[-1].bias.tolist() == pytest.approx([bias] * 3)
        path.write_bytes(b"")
    fallback = load_rough_policy(original, varied)
    assert fallback.specialist[-1].bias.tolist() == pytest.approx([0.1] * 3)


def test_combined_prediction_after_edits(combined_files):
    from combined_edits import combined_edit

    original, varied, _, _, combined = combined_files
    auto = load_rough_policy(original, varied)
    explicit = load_rough_policy(combined, varied)
    level = mechanism_level(8300000, "combo", "rough")
    calls = []
    with auto.specialist.register_forward_hook(lambda *_: calls.append(1)):
        for scene in (level, combined_edit(level, 48), level):
            assert propose_move(auto, scene) == propose_move(explicit, scene)
    assert len(calls) == 3


@pytest.fixture
def recovery_files(combined_files):
    original, varied, refined, ball, combined = combined_files
    recovery = original.with_name("rough_recovery.pt")
    model = create_rough_policy()
    with torch.no_grad():
        model[-1].bias.fill_(0.5)
    torch.save(model.state_dict(), recovery)
    return original, varied, refined, ball, combined, recovery


def test_prefer_recovery(recovery_files):
    original, varied, refined, ball, combined, recovery = recovery_files
    auto = load_rough_policy(original, varied)
    assert auto.specialist[-1].bias.tolist() == pytest.approx([0.5] * 3)
    assert not any(module.training for module in auto.modules())
    baseline = load_rough_policy(original, varied, prefer_refined=False)
    assert baseline.specialist[-1].bias.tolist() == pytest.approx([0.1] * 3)
    versions = [(refined, 0.2), (ball, 0.3), (combined, 0.4), (recovery, 0.5)]
    for path, bias in versions:
        explicit = load_rough_policy(path, varied)
        assert explicit.specialist[-1].bias.tolist() == pytest.approx([bias] * 3)
        assert propose_move(auto, Level()) == propose_move(explicit, Level())


@pytest.mark.parametrize("failure", ["empty", "wrong shape", "infinite"])
def test_recovery_fallback(recovery_files, failure):
    original, varied, _, _, combined, recovery = recovery_files
    if failure == "empty":
        recovery.write_bytes(b"")
    elif failure == "wrong shape":
        torch.save(create_policy().state_dict(), recovery)
    else:
        model = create_rough_policy()
        with torch.no_grad():
            model[-1].bias.fill_(float("inf"))
        torch.save(model.state_dict(), recovery)
    with pytest.raises(ValueError, match="rough_recovery.pt"):
        load_rough_policy(recovery, varied)
    auto = load_rough_policy(original, varied)
    assert auto.specialist[-1].bias.tolist() == pytest.approx([0.4] * 3)
    combined.write_bytes(b"")
    fallback = load_rough_policy(original, varied)
    assert fallback.specialist[-1].bias.tolist() == pytest.approx([0.3] * 3)


def test_recovery_stays_in_model_directory(rough_files, tmp_path, monkeypatch):
    original, varied, _ = rough_files
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    torch.save(create_rough_policy().state_dict(), "rough_recovery.pt")
    auto = load_rough_policy(original, varied)
    assert auto.specialist[-1].bias.tolist() == pytest.approx([0.2] * 3)


@pytest.mark.parametrize("index", [0, 16, 32, 48, 127, 255])
def test_recovery_symmetry_after_edits(recovery_files, index):
    from combined_edits import combined_edit

    original, varied, *_ = recovery_files
    auto = load_rough_policy(original, varied)
    level = mechanism_level(9200000 + index, "combo", "rough")
    changed = combined_edit(level, index)
    mirrored = mirror_level(changed)
    scenes = [
        changed,
        replace(changed, walls=changed.walls[::-1]),
        mirrored,
        replace(mirrored, walls=mirrored.walls[::-1]),
    ]
    inputs = []
    actions = []

    def record(module, args, output):
        inputs.append(args[0].clone())
        actions.append(output.clone())

    with auto.specialist.register_forward_hook(record):
        for scene in scenes:
            propose_move(auto, scene)
    assert len(inputs) == len(scenes)
    expected = torch.tensor([rough_features(changed)])
    for features, action in zip(inputs, actions, strict=True):
        torch.testing.assert_close(features, expected)
        torch.testing.assert_close(action, actions[0])


def test_precision_priority(recovery_files):
    original, varied, _, _, _, recovery = recovery_files
    precision = original.with_name("rough_precision.pt")
    model = create_rough_policy()
    with torch.no_grad():
        model[-1].bias.fill_(0.6)
    torch.save(model.state_dict(), precision)

    auto = load_rough_policy(original, varied)
    explicit = load_rough_policy(precision, varied)
    previous = load_rough_policy(recovery, varied)
    baseline = load_rough_policy(original, varied, prefer_refined=False)
    assert previous.specialist[-1].bias.tolist() == pytest.approx([0.5] * 3)
    assert baseline.specialist[-1].bias.tolist() == pytest.approx([0.1] * 3)
    assert not any(module.training for module in auto.modules())
    for name, value in auto.specialist.state_dict().items():
        assert torch.equal(value, model.state_dict()[name])
    level = mechanism_level(9800000, "combo", "rough")
    assert propose_move(auto, level) == propose_move(explicit, level)
    assert propose_move(auto, Level()) == propose_move(previous, Level())


@pytest.mark.parametrize("failure", ["empty", "wrong shape", "nan", "infinite"])
@pytest.mark.parametrize("filename", [
    "rough_precision.pt", "rough_diagonal.pt", "rough_lowered.pt", "rough_drops.pt",
])
def test_recent_weight_fallback(recovery_files, failure, filename):
    original, varied, _, _, _, recovery = recovery_files
    candidate = original.with_name(filename)
    if failure == "empty":
        candidate.write_bytes(b"")
    elif failure == "wrong shape":
        torch.save(create_policy().state_dict(), candidate)
    else:
        model = create_rough_policy()
        value = float("nan") if failure == "nan" else float("inf")
        with torch.no_grad():
            model[0].weight[0, 0] = value
        torch.save(model.state_dict(), candidate)

    with pytest.raises(ValueError, match=filename):
        load_rough_policy(candidate, varied)
    auto = load_rough_policy(original, varied)
    assert auto.specialist[-1].bias.tolist() == pytest.approx([0.5] * 3)
    recovery.write_bytes(b"")
    fallback = load_rough_policy(original, varied)
    assert fallback.specialist[-1].bias.tolist() == pytest.approx([0.4] * 3)


@pytest.fixture
def diagonal_files(recovery_files):
    original, varied, _, _, _, recovery = recovery_files
    precision = original.with_name("rough_precision.pt")
    diagonal = original.with_name("rough_diagonal.pt")
    model = create_rough_policy()
    with torch.no_grad():
        model[-1].bias.fill_(0.6)
        torch.save(model.state_dict(), precision)
        model[-1].bias.fill_(0.7)
        torch.save(model.state_dict(), diagonal)
    return original, varied, recovery, precision, diagonal


def test_diagonal_priority(diagonal_files):
    original, varied, recovery, precision, diagonal = diagonal_files
    auto = load_rough_policy(original, varied)
    assert auto.specialist[-1].bias.tolist() == pytest.approx([0.7] * 3)
    assert not any(module.training for module in auto.modules())
    baseline = load_rough_policy(original, varied, prefer_refined=False)
    assert baseline.specialist[-1].bias.tolist() == pytest.approx([0.1] * 3)
    for path, bias in ((recovery, 0.5), (precision, 0.6), (diagonal, 0.7)):
        explicit = load_rough_policy(path, varied)
        assert explicit.specialist[-1].bias.tolist() == pytest.approx([bias] * 3)
        assert propose_move(auto, Level()) == propose_move(explicit, Level())


def test_diagonal_uses_last_valid_weights(diagonal_files):
    original, varied, _, precision, diagonal = diagonal_files
    diagonal.write_bytes(b"")
    auto = load_rough_policy(original, varied)
    assert auto.specialist[-1].bias.tolist() == pytest.approx([0.6] * 3)
    precision.write_bytes(b"")
    auto = load_rough_policy(original, varied)
    assert auto.specialist[-1].bias.tolist() == pytest.approx([0.5] * 3)


def test_lowered_priority(diagonal_files):
    original, varied, _, precision, diagonal = diagonal_files
    lowered = original.with_name("rough_lowered.pt")
    model = create_rough_policy()
    with torch.no_grad():
        model[-1].bias.fill_(0.8)
    torch.save(model.state_dict(), lowered)

    auto = load_rough_policy(original, varied)
    explicit = load_rough_policy(lowered, varied)
    previous = load_rough_policy(diagonal, varied)
    baseline = load_rough_policy(original, varied, prefer_refined=False)
    assert previous.specialist[-1].bias.tolist() == pytest.approx([0.7] * 3)
    assert baseline.specialist[-1].bias.tolist() == pytest.approx([0.1] * 3)
    assert not any(module.training for module in auto.modules())
    for name, value in auto.specialist.state_dict().items():
        assert torch.equal(value, model.state_dict()[name])
    level = mechanism_level(11500000, "combo", "rough")
    x, y = level.ball
    moved = replace(level, ball=(x + 25, y - 40))
    assert propose_move(auto, moved) == propose_move(explicit, moved)
    assert propose_move(auto, Level()) == propose_move(previous, Level())


def test_lowered_fallback_order(diagonal_files):
    original, varied, _, precision, diagonal = diagonal_files
    lowered = original.with_name("rough_lowered.pt")
    for path, bias in ((lowered, 0.7), (diagonal, 0.6), (precision, 0.5)):
        path.write_bytes(b"")
        auto = load_rough_policy(original, varied)
        assert auto.specialist[-1].bias.tolist() == pytest.approx([bias] * 3)
        with pytest.raises(ValueError, match=path.name):
            load_rough_policy(path, varied)


@pytest.fixture
def drop_files(diagonal_files):
    original, varied, _, _, diagonal = diagonal_files
    lowered = original.with_name("rough_lowered.pt")
    drops = original.with_name("rough_drops.pt")
    model = create_rough_policy()
    with torch.no_grad():
        model[-1].bias.fill_(0.8)
        torch.save(model.state_dict(), lowered)
        model[-1].bias.fill_(0.9)
        torch.save(model.state_dict(), drops)
    return original, varied, diagonal, lowered, drops


def test_drop_priority(drop_files):
    original, varied, diagonal, lowered, drops = drop_files
    auto = load_rough_policy(original, varied)
    explicit = load_rough_policy(drops, varied)
    assert auto.specialist[-1].bias.tolist() == pytest.approx([0.9] * 3)
    assert not any(module.training for module in auto.modules())
    for name, value in auto.specialist.state_dict().items():
        assert torch.equal(value, explicit.specialist.state_dict()[name])
    for path, bias in ((diagonal, 0.7), (lowered, 0.8)):
        previous = load_rough_policy(path, varied)
        assert previous.specialist[-1].bias.tolist() == pytest.approx([bias] * 3)
        assert propose_move(auto, Level()) == propose_move(previous, Level())
    baseline = load_rough_policy(original, varied, prefer_refined=False)
    assert baseline.specialist[-1].bias.tolist() == pytest.approx([0.1] * 3)


def test_drop_fallback_order(drop_files):
    original, varied, _, lowered, drops = drop_files
    for path, bias in ((drops, 0.8), (lowered, 0.7)):
        path.write_bytes(b"")
        auto = load_rough_policy(original, varied)
        assert auto.specialist[-1].bias.tolist() == pytest.approx([bias] * 3)
        with pytest.raises(ValueError, match=path.name):
            load_rough_policy(path, varied)
