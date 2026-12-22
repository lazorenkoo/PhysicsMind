from unittest.mock import Mock

import pytest
import torch

from rough_policy import rough_features
from train_rough import count_hits, training_data, validation_levels


def test_rough_targets_replay():
    inputs, targets = training_data(6000000, 6)
    levels = validation_levels(6000000, 6)
    assert inputs.shape == (6, 11)
    assert targets.shape == (6, 3)
    assert torch.equal(inputs, torch.tensor([rough_features(level) for level in levels]))
    model = Mock(return_value=targets)
    assert count_hits(model, levels) == 6
    model.assert_called_once()


@pytest.mark.parametrize("generate", [training_data, validation_levels])
def test_empty_rough_set(generate):
    with pytest.raises(ValueError):
        generate(6000000, 0)


def test_cached_batches(tmp_path, monkeypatch):
    from train_rough import cached_batches

    expected = training_data(6000000, 3)
    batches = cached_batches(tmp_path, 6000000, 3, size=2)
    assert len(list(tmp_path.glob("*.pt"))) == 2
    monkeypatch.setattr("train_rough.training_data", Mock(side_effect=AssertionError))
    loaded = cached_batches(tmp_path, 6000000, 3, size=2)
    for result in (batches, loaded):
        assert all(torch.equal(a, b) for a, b in zip(expected, result))


def test_cache_mismatch(tmp_path):
    from train_rough import cached_data

    path = tmp_path / "data.pt"
    cached_data(path, 6000000, 2)
    with pytest.raises(ValueError, match="seed"):
        cached_data(path, 6000001, 2)
    with pytest.raises(ValueError, match="shape"):
        cached_data(path, 6000000, 1)
    data = torch.load(path, weights_only=True)
    data["targets"][0, 0] = float("nan")
    torch.save(data, path)
    with pytest.raises(ValueError, match="Invalid values"):
        cached_data(path, 6000000, 2)


def test_centered_training():
    from tune_rough import fit

    inputs, targets = training_data(6000000, 4)
    validation = validation_levels(6000010, 2)
    first, epoch, hits = fit(inputs, targets, validation, epochs=2)
    second, _, _ = fit(inputs, targets, validation, epochs=2)
    assert epoch == 2 and 0 <= hits <= 2
    assert all(torch.equal(first[key], second[key]) for key in first)
    assert torch.count_nonzero(first["4.weight"][0]) == 0
    assert first["4.bias"][0] == 0
    targets[0, 0] = 0.1
    with pytest.raises(ValueError, match="centered"):
        fit(inputs, targets, validation, epochs=2)


def test_reward_selection(monkeypatch):
    from reinforce_rough import train
    from rough_policy import create_rough_policy

    model = create_rough_policy()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    levels = validation_levels(6000020, 4)
    monkeypatch.setattr("reinforce_rough.count_hits", Mock(side_effect=[3, 2]))
    weights, step, hits = train(model, levels, levels, steps=1)
    assert (step, hits) == (0, 3)
    for key, value in initial.items():
        assert torch.equal(weights[key], value)
        assert torch.equal(model.state_dict()[key], value)


@pytest.mark.parametrize("settings", [{"lr": 0}, {"noise_scale": -1}, {"steps": 0}])
def test_reward_settings(settings):
    from reinforce_rough import train

    with pytest.raises(ValueError, match="positive"):
        train(None, [None], [None], **settings)


def test_refinement_files(tmp_path, monkeypatch):
    import reinforce_rough as training
    from rough_policy import create_rough_policy

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "rough_reward.pt"
    output = tmp_path / "rough_refined.pt"
    torch.save(create_rough_policy().state_dict(), source)
    before = source.read_bytes()
    levels = Mock(side_effect=[["train"], ["validation"]])
    monkeypatch.setattr(training, "validation_levels", levels)
    monkeypatch.setattr(training.torch, "set_num_threads", Mock())
    fit = Mock(return_value=({"score": 42}, 40, 42))
    monkeypatch.setattr(training, "train", fit)
    training.run(refine=True)
    assert source.read_bytes() == before
    assert torch.load(output, weights_only=True) == {"score": 42}
    assert [call.args for call in levels.call_args_list] == [(6110000, 1500), (6200000, 500)]
    assert fit.call_args.kwargs == {"lr": 0.00006, "noise_scale": 0.6}
    with pytest.raises(FileExistsError):
        training.run(refine=True)


def test_independent_rough_levels():
    from compare_refined import rough_levels
    from training_levels import mirror_level

    original = validation_levels(6000050, 5)
    levels = rough_levels(6000050, 5)
    assert levels[::2] == original[::2]
    assert levels[1::2] == [mirror_level(level) for level in original[1::2]]
    with pytest.raises(ValueError):
        rough_levels(6000050, 0)


def test_refined_comparison(monkeypatch, capsys):
    import compare_refined

    levels = validation_levels(6000060, 2)
    counts = Mock(return_value=[0, 1, 0, 1])
    metrics = Mock(side_effect=[{"hits": 1}, {"hits": 2}])
    monkeypatch.setattr(compare_refined, "paired_counts", counts)
    monkeypatch.setattr(compare_refined, "measure_combo", metrics)
    compare_refined.compare("old", "new", levels)
    counts.assert_called_once_with("old", "new", levels)
    assert [call.args for call in metrics.call_args_list] == [("old", levels), ("new", levels)]
    assert "Original 1 Refined 2" in capsys.readouterr().out


def test_previous_groups():
    from compare_refined import previous_levels
    from rough_policy import rough_features

    groups = previous_levels(6000100, 2)
    assert len(groups) == 8
    for levels in groups.values():
        assert len(levels) == 2
        assert all(rough_features(level) is None for level in levels)
    for material in ("soft", "ice"):
        right, left = groups["varied " + material]
        assert right.walls[0].surface == left.walls[0].surface == material
        assert right.ball[0] < right.target[0]
        assert left.ball[0] > left.target[0]


def test_detect_changed_shot(monkeypatch):
    from compare_refined import check_previous
    from physics import Level

    groups = {"standard": [Level()]}
    predict = Mock(side_effect=[(None, "a"), (None, "b")])
    monkeypatch.setattr("compare_refined.propose_move", predict)
    with pytest.raises(AssertionError, match="standard at 0"):
        check_previous("old", "new", groups)
    with pytest.raises(ValueError, match="Unexpected rough"):
        check_previous("old", "new", {"invalid": validation_levels(6000000, 1)})


def test_edited_groups():
    from dataclasses import replace
    from compare_edits import edited_groups
    from compare_refined import rough_levels
    from rough_policy import rough_features

    groups = edited_groups(6000500, 4)
    assert list(groups) == ["target", "spring", "ball"]
    for index, (name, levels) in enumerate(groups.items()):
        originals = rough_levels(6000500 + 4 * index, 4)
        for before, after in zip(originals, levels, strict=True):
            assert rough_features(after) is not None
            if name == "spring":
                a, b = before.walls[1], after.walls[1]
                assert abs(a.spring_height - b.spring_height) == 20
                assert replace(b, spring_height=a.spring_height) == a
                assert before.walls[0] == after.walls[0]
            else:
                x, y = getattr(before, name)
                new_x, new_y = getattr(after, name)
                assert new_x == x and abs(new_y - y) == 25
                assert replace(after, **{name: (x, y)}) == before


def test_reward_reproducibility(monkeypatch, tmp_path):
    import reinforce_rough as training
    from policy import create_policy, load_rough_policy, propose_move
    from rough_policy import create_rough_policy

    torch.manual_seed(77)
    original = create_rough_policy()
    levels = validation_levels(6000200, 8)
    validation = validation_levels(6000300, 3)
    # Force selection of the trained weights even on a tiny validation set.
    scores = Mock(side_effect=[0, 1, 0, 1])
    monkeypatch.setattr(training, "count_hits", scores)
    first, step, hits = training.train(original, levels, validation, steps=3)
    torch.manual_seed(999)
    second, other_step, other_hits = training.train(original, levels, validation, steps=3)
    assert (step, hits) == (other_step, other_hits) == (3, 1)
    assert any(not torch.equal(first[k], v) for k, v in original.state_dict().items())
    assert all(torch.equal(first[k], second[k]) for k in first)

    baseline = tmp_path / "rough_policy.pt"
    varied = tmp_path / "varied_policy.pt"
    torch.save(original.state_dict(), baseline)
    torch.save(create_policy().state_dict(), varied)
    torch.save(first, tmp_path / "rough_refined.pt")
    loaded = load_rough_policy(baseline, varied)
    assert all(torch.equal(first[k], v) for k, v in loaded.specialist.state_dict().items())
    expected = create_rough_policy()
    expected.load_state_dict(second)
    inputs = torch.tensor([rough_features(level) for level in validation])
    with torch.no_grad():
        actions = expected(inputs).tolist()
    for level, action in zip(validation, actions, strict=True):
        move = training.decode_move(level, action)
        actual = propose_move(loaded, level)
        assert actual is not None and move is not None
        assert actual.x == pytest.approx(move.x, abs=0.0001)
        assert actual.y == pytest.approx(move.y, abs=0.0001)
        assert actual.angle == pytest.approx(move.angle, abs=0.0001)
