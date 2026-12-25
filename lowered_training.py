from diagonal_edits import DISTANCES, OFFSETS
from diagonal_training import training_groups
from lowered_ball import lowered_groups
from rough_policy import rough_features


def select_lowered(groups, per_side, distances=DISTANCES):
    if per_side < 1:
        raise ValueError("Expected levels for both directions")
    selected = []
    for distance in distances:
        levels = groups.get(distance, [])
        for right in (True, False):
            matches = [level for level in levels
                       if (level.ball[0] < level.target[0]) == right
                       and rough_features(level) is not None]
            if len(matches) < per_side:
                raise ValueError(f"Too few supported levels at distance {distance}")
            selected.extend(matches[:per_side])
    return selected


def low_training_groups(start, blocks):
    if blocks < 1:
        raise ValueError("Expected at least one block")
    size = 4 * len(OFFSETS) * blocks
    per_side = size // (2 * len(DISTANCES))
    pool_size = size + 4 * len(DISTANCES)
    pool = lowered_groups(start, pool_size, drop=40)
    lowered = select_lowered(pool, per_side)
    groups = training_groups(start + pool_size, blocks)
    groups["lowered"] = lowered
    return groups
