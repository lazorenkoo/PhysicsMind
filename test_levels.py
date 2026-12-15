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
