from dataclasses import replace
from unittest.mock import patch

import pytest

from mechanics import follows_slope, mechanism_level
from physics import simulate


@pytest.mark.parametrize("surface", ["spring", "soft"])
def test_reference_shot_needs_wall(surface):
    with patch("mechanics.simulate", wraps=simulate) as check:
        level = mechanism_level(32, surface)
    move = check.call_args.args[1]
    result = simulate(level, move, record=True)
    assert result.hit
    assert not simulate(replace(level, walls=()), move).hit
    assert level == mechanism_level(32, surface)
    if surface == "soft":
        assert follows_slope(result.trajectory, level.walls[0])
    else:
        assert result.spring_launches > 0


@pytest.mark.parametrize("surface", ["spring", "soft"])
def test_mechanism_counts(surface):
    from mechanics_benchmark import measure
    with patch("mechanics.simulate", wraps=simulate) as check:
        level = mechanism_level(47, surface)
    move = check.call_args.args[1]
    with patch("mechanics_benchmark.propose_move", side_effect=[move, None]):
        stats = measure(None, [level, level])
    assert stats == dict(total=2, invalid=1, hits=1, used=1, used_hits=1, lost_without=1)


def test_mechanism_batch():
    from levels import generate_level
    from train_policy import mechanism_batch
    from training_levels import training_level

    levels = mechanism_batch(500, 5)
    assert levels == [generate_level(500), training_level(501, 0),
                      mechanism_level(502, "spring"), mechanism_level(503, "soft"),
                      generate_level(504)]


def test_benchmark_sets():
    from mechanics_benchmark import benchmark_sets

    groups = benchmark_sets(2200000, 4)
    assert groups == benchmark_sets(2200000, 4)
    assert set(groups) == {"standard", "hard", "ramps", "spring", "soft"}
    assert all(len(levels) == 4 for levels in groups.values())
    assert groups["spring"][0] == mechanism_level(2200012, "spring")
    assert groups["soft"][0] == mechanism_level(2200016, "soft")


@pytest.mark.parametrize("surface, expected", [
    ("spring", "Spring x1"),
    ("soft", "Along slope"),
])
def test_report_tracks_motion(surface, expected):
    from game import shot_report

    with patch("mechanics.simulate", wraps=simulate) as check:
        level = mechanism_level(32, surface)
    move = check.call_args.args[1]
    result = simulate(level, move, record=True)
    text = shot_report("CNN Mechanics", level, move, result)
    assert expected in text
    before = replace(result, hit=False, trajectory=[level.ball], spring_launches=0)
    assert expected not in shot_report("CNN Mechanics", level, move, before)


def test_horizontal_contact_is_not_a_slope():
    from game import shot_report
    from physics import Level, Platform, Result, Wall

    level = Level(walls=(Wall((0, 100), (300, 100), "soft"),))
    result = Result(False, [(x, 120) for x in range(100)])
    assert follows_slope(result.trajectory, level.walls[0])
    text = shot_report("CNN", level, Platform(120, 150, -15), result)
    assert "Along slope" not in text


def test_balanced_batch():
    from train_policy import balanced_batch, mechanism_batch, ramp_batch

    levels = balanced_batch(2400000, 33)
    assert levels[:16] == ramp_batch(2400000, 16)
    assert levels[16:] == mechanism_batch(2400016, 17)


def test_balanced_checkpoint(tmp_path):
    from policy import create_policy
    from train_policy import train_policy

    path = tmp_path / "state.pt"
    policy = create_policy()
    train_policy(policy, steps=2, batch_size=8, checkpoint=path, balanced=True, stop_after=1)
    with pytest.raises(ValueError, match="settings"):
        train_policy(policy, steps=2, batch_size=8, checkpoint=path, mechanisms=True, resume=True)
    scores = train_policy(policy, steps=2, batch_size=8, checkpoint=path, balanced=True, resume=True)
    assert len(scores) == 2


def test_paired_results():
    from paired_benchmark import paired_counts

    outcomes = [False, False, False, True, True, False, True, True, False, True]
    with patch("paired_benchmark.hit", side_effect=outcomes) as hit:
        assert paired_counts("old", "new", range(5)) == [1, 2, 1, 1]
    assert [call.args[1] for call in hit.call_args_list] == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_exact_paired_probability():
    from paired_benchmark import mcnemar_exact

    assert mcnemar_exact(0, 0) == 1
    assert mcnemar_exact(3, 3) == 1
    assert mcnemar_exact(6, 0) == mcnemar_exact(0, 6) == 0.03125
    assert mcnemar_exact(1, 7) == 18 / 256


@pytest.mark.parametrize("seed", [12, 35, 101])
def test_combo_needs_both_surfaces(seed):
    with patch("mechanics.simulate", wraps=simulate) as check:
        level = mechanism_level(seed, "combo")
    move = check.call_args.args[1]
    slope, spring = level.walls
    assert (slope.surface, spring.surface) == ("soft", "spring")
    result = simulate(level, move, record=True)
    assert result.hit and result.spring_launches
    assert follows_slope(result.trajectory, slope)
    for walls in ((), (slope,), (spring,)):
        assert not simulate(replace(level, walls=walls), move).hit
    assert level == mechanism_level(seed, "combo")


def test_combo_metrics():
    from combo_benchmark import measure_combo

    with patch("mechanics.simulate", wraps=simulate) as check:
        level = mechanism_level(32, "combo")
    move = check.call_args.args[1]
    with patch("combo_benchmark.propose_move", side_effect=[move, None]) as propose:
        counts = measure_combo(None, [level, level])
    assert propose.call_count == 2
    assert counts == dict(total=2, invalid=1, hits=1, used_both=1, both_hits=1,
                          lost_without_slope=1, lost_without_spring=1, required_both=1)


def test_combo_batch_and_bonus():
    from train_policy import balanced_batch, combo_batch, reward

    with patch("mechanics.simulate", wraps=simulate) as check:
        level = mechanism_level(32, "combo")
    move = check.call_args.args[1]
    levels = combo_batch(32, 8)
    assert levels[:2] == [level, mechanism_level(33, "combo")]
    assert levels[2:] == balanced_batch(34, 6)
    assert reward(level, move) == 2
    assert reward(level, move, combo=True) == 3
    assert reward(level, None, combo=True) == -1


def test_combo_comparison_sets():
    from compare_combo import comparison_sets
    from training_levels import mirror_level

    groups = comparison_sets(3300000, 4)
    assert len(groups) == 6
    assert all(len(group) == 4 for group in groups.values())
    assert groups["combo"][0] == mechanism_level(3300020, "combo")
    assert groups["combo"][1] == mirror_level(mechanism_level(3300021, "combo"))


def test_combo_report_labels(capsys):
    from paired_benchmark import report

    report("combo", [2, 4, 1, 3], "Balanced", "Combo")
    assert "combo levels 10 Balanced 4 Combo 7 wins 4 losses 1" in capsys.readouterr().out


@pytest.mark.parametrize("material", ["soft", "ice", "rough"])
def test_varied_combo(material):
    shapes = set()
    for seed in range(6):
        with patch("mechanics.simulate", wraps=simulate) as check:
            level = mechanism_level(seed, "combo", material)
        move = check.call_args.args[1]
        slope, spring = level.walls
        assert slope.surface == material
        shapes.add((slope.end[0] - slope.start[0], slope.start[1] - slope.end[1]))
        result = simulate(level, move, record=True)
        assert result.hit and result.spring_launches
        assert follows_slope(result.trajectory, slope)
        for wall in (slope, spring):
            assert not simulate(replace(level, walls=(wall,)), move).hit
        assert level == mechanism_level(seed, "combo", material)
    assert len(shapes) > 1


def test_invalid_combo_surface():
    with pytest.raises(ValueError):
        mechanism_level(1, "combo", "spring")
    with pytest.raises(ValueError):
        mechanism_level(1, "soft", "ice")


def test_varied_sets():
    from training_levels import mirror_level
    from varied_benchmark import varied_sets

    groups = varied_sets(4000000, 2)
    assert len(groups) == 6
    for i, material in enumerate(("soft", "ice", "rough")):
        right = groups[material + " right"]
        left = groups[material + " left"]
        assert len(right) == 2
        assert right[0] == mechanism_level(4000000 + i * 2, "combo", material)
        assert left == [mirror_level(level) for level in right]
        assert all(level.ball[0] > level.target[0] for level in left)
    with pytest.raises(ValueError):
        varied_sets(4000000, 0)


def test_varied_training_mix():
    from train_policy import combo_batch, varied_batch

    levels = varied_batch(4100000, 17)
    assert [level.walls[0].surface for level in levels[:8]] == [
        "rough", "ice", "rough", "soft", "rough", "ice", "rough", "soft"]
    assert levels[8:] == combo_batch(4100008, 9)


def test_varied_mode_conflict():
    from train_policy import train_policy

    with pytest.raises(ValueError, match="training mode"):
        train_policy(None, combo=True, varied=True)


def test_surface_groups_use_each_seed_once():
    from compare_varied import surface_groups
    from training_levels import mirror_level

    groups = surface_groups(4310000, 3)
    assert len(groups) == 3
    for index, material in enumerate(("soft", "ice", "rough")):
        seed = 4310000 + index * 3
        levels = groups["varied " + material]
        assert levels == [mechanism_level(seed, "combo", material),
                          mirror_level(mechanism_level(seed + 1, "combo", material)),
                          mechanism_level(seed + 2, "combo", material)]


def test_surface_comparison_totals(capsys):
    from compare_varied import compare

    with patch("compare_varied.paired_counts", side_effect=[[1, 2, 0, 1], [1, 0, 1, 2]]):
        total = compare(None, None, {"a": [], "b": []}, "Combined")
    assert total == [2, 2, 1, 3]
    assert "Combined levels 8 Combo 4 Varied 5" in capsys.readouterr().out


def test_rough_slope_retry():
    level = mechanism_level(4311093, "combo", "rough")
    assert level.walls[0].surface == "rough"
