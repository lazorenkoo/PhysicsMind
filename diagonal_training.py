from combined_edits import combined_groups
from diagonal_edits import OFFSETS, diagonal_groups
from rough_policy import rough_features


def balanced_diagonals(groups, blocks):
    if blocks < 1:
        raise ValueError("Expected at least one block")
    selected = []
    for offset in OFFSETS:
        levels = groups.get(offset, [])
        for right in (True, False):
            matches = []
            for level in levels:
                if (level.ball[0] < level.target[0]) != right:
                    continue
                if rough_features(level) is not None:
                    matches.append(level)
                if len(matches) == blocks:
                    break
            if len(matches) < blocks:
                raise ValueError(f"Too few supported levels for {offset}, right={right}")
            selected.extend(matches)
    return selected


def training_groups(start, blocks):
    if blocks < 1:
        raise ValueError("Expected at least one block")
    size = 2 * len(OFFSETS) * blocks
    groups = combined_groups(start, size // 8)
    pool = diagonal_groups(start + size, size + 4 * len(OFFSETS))
    groups["diagonal"] = balanced_diagonals(pool, blocks)
    return groups
