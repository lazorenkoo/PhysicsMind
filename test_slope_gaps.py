from dataclasses import replace

from physics import Level, Wall
from slope_gaps import gap_groups, slope_gap
from training_levels import mirror_level


def test_slope_gap_orientation():
    slope = Wall((300, 240), (460, 180), "rough")
    spring = Wall((520, 100), (580, 100), "spring")
    level = Level(ball=(120, 400), walls=(spring, slope))
    reverse = replace(slope, start=slope.end, end=slope.start)
    assert slope_gap(level) == (180, 160)
    assert slope_gap(mirror_level(level)) == (180, 160)
    assert slope_gap(replace(level, walls=(reverse, spring))) == (180, 160)


def test_gap_boundaries():
    slope = Wall((300, 240), (460, 180), "rough")
    levels = [Level(ball=(x, y), walls=(slope,))
              for x in (100, 101) for y in (419, 420)]
    groups = gap_groups(levels)
    assert groups["low", "far"] == [levels[0]]
    assert groups["high", "far"] == [levels[1]]
    assert groups["low", "near"] == [levels[2]]
    assert groups["high", "near"] == [levels[3]]
