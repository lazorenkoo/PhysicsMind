from diagonal_edits import DISTANCES
from diagonal_training import training_groups
from drop_directions import drop_groups
from lowered_training import select_lowered


DROPS = (30, 35, 40, 45, 50, 55)


def varied_drop_groups(start, blocks):
    if blocks < 1:
        raise ValueError("Expected at least one block")
    per_side = 2 * blocks
    pool_size = 2 * len(DISTANCES) * (per_side + 2)
    stride = pool_size + pool_size // 6
    diagonal = []
    vertical = []
    for i, drop in enumerate(DROPS):
        pool = drop_groups(start + i * stride, pool_size, drop)
        diagonal.extend(select_lowered(pool, per_side))
        vertical.extend(select_lowered(pool, per_side, distances=(0,)))
    groups = training_groups(start + len(DROPS) * stride, blocks)
    groups["lowered"] = diagonal
    groups["vertical"] = vertical
    return groups
