import pytest

from game import can_place
from levels import find_solution, generate_level
from physics import simulate


@pytest.mark.parametrize("seed", [2, 3, 4, 5, 6])
def test_generated_level(seed):
    level = generate_level(seed)
    assert level == generate_level(seed)
    solution = find_solution(level)
    assert solution is not None
    assert can_place(level, solution)
    assert simulate(level, solution).hit


def test_match_levels(tmp_path):
    from dataset import save_examples
    from levels import match_levels

    filename = tmp_path / "train.npz"
    original = match_levels(seed=42, training_file=filename)
    assert len(set(original)) == 10
    save_examples(filename, [(original[0], 1)])

    levels = match_levels(seed=42, training_file=filename)
    assert len(set(levels)) == 10
    assert original[0] not in levels
    assert levels[:9] == original[1:]
