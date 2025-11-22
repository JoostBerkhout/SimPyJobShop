import pytest

from pyjobshop import Solution, TaskData
from simpyjobshop.solvers.ortools import SimCPModel

find_schedule_per_resource = SimCPModel.find_schedule_per_resource


def test_find_schedule_per_resource():
    """
    Tests the find_schedule_per_resource function.

    TODO: Perhaps split into multiple tests?
    """

    sol = Solution([TaskData(0, [0], 0, 1), TaskData(1, [0], 1, 3)])
    exp_schedule = {0: [0, 1]}
    assert find_schedule_per_resource(sol) == exp_schedule

    # Switch order
    sol = Solution([TaskData(0, [0], 1, 3), TaskData(1, [0], 0, 1)])
    exp_schedule = {0: [1, 0]}
    assert find_schedule_per_resource(sol) == exp_schedule

    # On different resources
    sol = Solution([TaskData(0, [0], 0, 1), TaskData(1, [1], 1, 3)])
    exp_schedule = {0: [0], 1: [1]}
    assert find_schedule_per_resource(sol) == exp_schedule

    # Task using multiple resources
    sol = Solution([TaskData(0, [0], 0, 1), TaskData(1, [0, 1], 1, 3)])
    exp_schedule = {0: [0, 1], 1: [1]}
    assert find_schedule_per_resource(sol) == exp_schedule

    # Task using multiple resources, different order
    sol = Solution([TaskData(0, [0], 1, 3), TaskData(1, [0, 1], 0, 1)])
    exp_schedule = {0: [1, 0], 1: [1]}
    assert find_schedule_per_resource(sol) == exp_schedule

    # Task with 0 duration should be correctly placed
    sol = Solution(
        [
            TaskData(0, [0], 1, 3),
            TaskData(1, [0, 1], 0, 1),
            TaskData(2, [0], 1, 1),
        ]
    )
    exp_schedule = {0: [1, 2, 0], 1: [1]}
    assert find_schedule_per_resource(sol) == exp_schedule

    # Also when using multiple resources
    sol = Solution(
        [
            TaskData(0, [0], 1, 3),
            TaskData(1, [0, 1], 0, 1),
            TaskData(2, [0, 1], 1, 1),
        ]
    )
    exp_schedule = {0: [1, 2, 0], 1: [1, 2]}
    assert find_schedule_per_resource(sol) == exp_schedule

    # A task that is not present should be ignored
    sol = Solution(
        [TaskData(0, [0], 0, 1, present=False), TaskData(1, [0], 1, 3)]
    )
    exp_schedule = {0: [1]}
    assert find_schedule_per_resource(sol) == exp_schedule

    # All tasks not presents should lead to empty schedule
    sol = Solution(
        [
            TaskData(0, [0], 0, 1, present=False),
            TaskData(1, [0], 1, 3, present=False),
        ]
    )
    exp_schedule = {}
    assert find_schedule_per_resource(sol) == exp_schedule

    # Two consecutive 0-duration tasks should lead to a warning
    sol = Solution(
        [
            TaskData(0, [0], 0, 0),
            TaskData(1, [0], 0, 0),
        ]
    )
    exp_schedule = {0: [0, 1]}  # this one is chosen (but could also be 1 -> 0)
    with pytest.warns(UserWarning, match="Ambiguous task order"):
        assert find_schedule_per_resource(sol) == exp_schedule


def test_find_schedule_caching_behavior():
    """
    Test that find_schedule_per_resource caches the computed schedule on
    the Solution instance as ``_schedule_per_resource`` and that deleting
    the attribute forces recomputation (i.e., a new object is created).
    """
    sol = Solution([TaskData(0, [0], 0, 1), TaskData(1, [0], 1, 3)])

    # First call computes and stores the schedule
    first = find_schedule_per_resource(sol)
    assert hasattr(sol, "_schedule_per_resource")
    assert first is sol._schedule_per_resource

    # Second call should return the same object (cached)
    second = find_schedule_per_resource(sol)
    assert second is first

    # Deleting the attribute should force recomputation
    del sol._schedule_per_resource
    assert not hasattr(sol, "_schedule_per_resource")
    third = find_schedule_per_resource(sol)
    assert third == first
    assert third is not first

    # Clean up: ensure attribute present again
    assert hasattr(sol, "_schedule_per_resource")
