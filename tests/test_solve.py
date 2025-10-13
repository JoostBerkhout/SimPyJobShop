import pytest
from ortools.sat.python import cp_model

from pyjobshop import Solution, TaskData
from simpyjobshop.DiscreteRV import CustomRV
from simpyjobshop.RandomModel import RandomModel
from tests.example_problems import (
    one_machine_with_setup,
    two_machines_with_setup,
)


def test_fix_solution_one_machine():
    """
    Tests if fix_solution() correctly fixes a solution for one machine.
    """

    rand_model = one_machine_with_setup()
    result = rand_model.solve(display=False)
    assert result.status.value == "Optimal"
    assert result.objective == 3
    assert result.best.tasks[0] == TaskData(0, [0], 0, 1)
    assert result.best.tasks[1] == TaskData(1, [0], 1, 3)

    # Create worst solution task2 -> task1 (with setup time)
    task1 = TaskData(mode=0, resources=[0], start=12, end=13)
    task2 = TaskData(mode=1, resources=[0], start=0, end=2)
    solution = Solution(tasks=[task1, task2])

    # Solve again while fixing solution
    result2 = rand_model.solve(fix_solution=solution, display=False)
    assert result2.status.value == "Optimal"
    assert result2.objective == 13
    assert result2.best.tasks[0] == task1
    assert result2.best.tasks[1] == task2


def test_fix_solution_two_machines():
    """
    Tests if fix_solution() correctly fixes a solution for multiple machines.
    """

    rand_model = two_machines_with_setup()
    result = rand_model.solve(display=False)
    assert result.status.value == "Optimal"
    assert result.objective == 3
    assert result.best.tasks[0] == TaskData(0, [0], 0, 1)
    assert result.best.tasks[1] == TaskData(2, [0], 1, 3)

    # Create worst solution task2 -> task1 (with setup time)
    task1 = TaskData(mode=1, resources=[1], start=30, end=40)
    task2 = TaskData(mode=3, resources=[1], start=0, end=20)
    solution = Solution(tasks=[task1, task2])

    # Solve again while fixing solution
    result2 = rand_model.solve(fix_solution=solution, display=False)
    assert result2.status.value == "Optimal"
    assert result2.objective == 40
    assert result2.best.tasks[0] == task1
    assert result2.best.tasks[1] == task2


def test_solve_exclude_solutions_one_machine():
    """
    Tests solve where solutions are excluded.
    """

    rand_model = one_machine_with_setup()
    result1 = rand_model.solve(display=False)

    # Now solve again excluding the previous solution
    result2 = rand_model.solve(display=False, exclude_solutions=[result1.best])
    assert result2.status.value == "Optimal"
    assert result2.objective == 13
    task1 = TaskData(mode=0, resources=[0], start=12, end=13)
    task2 = TaskData(mode=1, resources=[0], start=0, end=2)
    exp_solution = Solution(tasks=[task1, task2])
    assert result2.best == exp_solution

    # Since there are only two solutions, we can do some tests:

    # i) Excluding the second solution should return the first one again
    result3 = rand_model.solve(display=False, exclude_solutions=[result2.best])
    assert result3.status.value == "Optimal"
    assert result3.objective == 3
    assert result3.best.tasks == result1.best.tasks

    # ii) Excluding both solutions should lead to infeasibility
    excl_sols = [result1.best, result2.best]
    result4 = rand_model.solve(display=False, exclude_solutions=excl_sols)
    assert result4.status.value == "Infeasible"


def test_solve_exclude_solutions_one_machine_0_duration():
    """
    Tests solve where solutions are excluded in case durations are 0.
    When two 0-duration tasks start and end together on the same machine, their
    order is considered ambiguous and an exclusion should lead to a warning.
    """

    rand_model = one_machine_with_setup(0, 0)
    result1 = rand_model.solve(display=False)
    with pytest.warns(UserWarning, match="Ambiguous task order"):
        excl_sols = [result1.best]
        result2 = rand_model.solve(display=False, exclude_solutions=excl_sols)
    assert result2.status.value == "Infeasible"

    # Create worst solution task2 -> task1 (with setup time)
    task1 = TaskData(mode=0, resources=[0], start=10, end=10)
    task2 = TaskData(mode=1, resources=[0], start=0, end=0)
    solution = Solution(tasks=[task1, task2])

    # If we exclude the worst solution, we should get the other one
    # (because in this case there is setup time, so start and end times are
    #  not equal and thus it is assumed meaningful to exclude the solution)
    result3 = rand_model.solve(display=False, exclude_solutions=[solution])
    assert result3.status.value == "Optimal"
    assert result3.objective == 0
    assert result1.best == result3.best


def test_solve_exclude_solutions_two_machines():
    """
    Tests that the exclude_solutions parameter works with OR-Tools in case
    of multiple machines.
    """

    rand_model = two_machines_with_setup()

    # There are 6 different solutions, let's find them all
    all_solutions = []
    for _ in range(6):
        result = rand_model.solve(
            display=False, exclude_solutions=all_solutions
        )
        all_solutions.append(result.best)

    # Check whether best solution is correct
    task1 = TaskData(mode=0, resources=[0], start=0, end=1)
    task2 = TaskData(mode=2, resources=[0], start=1, end=3)
    best_solution = Solution(tasks=[task1, task2])
    assert all_solutions[0] == best_solution

    # Check whether worst solution is correct
    task1 = TaskData(mode=1, resources=[1], start=30, end=40)
    task2 = TaskData(mode=3, resources=[1], start=0, end=20)
    worst_solution = Solution(tasks=[task1, task2])
    assert all_solutions[-1] == worst_solution

    # Excluding all solutions should lead to infeasibility
    result = rand_model.solve(display=False, exclude_solutions=all_solutions)
    assert result.status.value == "Infeasible"


def test_solve_exclude_solutions_two_machines_0_durations():
    """
    Tests that the exclude_solutions parameter works with OR-Tools in case
    of multiple machines.
    """

    rand_model = two_machines_with_setup(0, 0)
    result = rand_model.solve(display=False)

    # Check whether best solution is correct
    task1 = TaskData(mode=0, resources=[0], start=0, end=0)
    task2 = TaskData(mode=2, resources=[0], start=0, end=0)
    best_solution = Solution(tasks=[task1, task2])
    assert result.best == best_solution

    # Let's exclude the best
    with pytest.warns(UserWarning, match="Ambiguous task order"):
        excl_sols = [result.best]
        result2 = rand_model.solve(display=True, exclude_solutions=excl_sols)

    # We should be able to find 3 other solutions
    excl_sols.append(result2.best)
    for _ in range(3):
        with pytest.warns(UserWarning, match="Ambiguous task order"):
            result = rand_model.solve(
                display=False, exclude_solutions=excl_sols
            )
            excl_sols.append(result.best)

    # Excluding all solutions should lead to infeasibility
    with pytest.warns(UserWarning, match="Ambiguous task order"):
        result = rand_model.solve(display=False, exclude_solutions=excl_sols)
    assert result.status.value == "Infeasible"


def test_fix_and_exclude_same_solution():
    """
    Tests if fixing and excluding the same solution leads to infeasibility.
    """

    rand_model = one_machine_with_setup()
    task1 = TaskData(mode=0, resources=[0], start=12, end=13)
    task2 = TaskData(mode=1, resources=[0], start=0, end=2)
    solution = Solution(tasks=[task1, task2])

    result = rand_model.solve(
        display=False, fix_solution=solution, exclude_solutions=[solution]
    )
    assert result.status.value == "Infeasible"


class DummyCallback(cp_model.CpSolverSolutionCallback):
    def __init__(self):
        cp_model.CpSolverSolutionCallback.__init__(self)

    def on_solution_callback(self):
        print("New solution found!")


def test_log_solve(capfd):
    """
    Tests if logging in solve() works.
    """

    rand_model = one_machine_with_setup()
    task1 = TaskData(mode=0, resources=[0], start=12, end=13)
    task2 = TaskData(mode=1, resources=[0], start=0, end=2)
    solution = Solution(tasks=[task1, task2])

    rand_model.solve(
        display=True,
        fix_solution=solution,
        exclude_solutions=[solution],
        initial_solution=solution,
        callback=DummyCallback(),
    )
    printed = capfd.readouterr().out
    assert "A given solution will be fixed" in printed
    assert "solution(s) will be excluded" in printed
    assert "Initial solution provided for warm start" in printed
    assert "A callback of type" in printed
    assert "DummyCallback" in printed

    rand_model.solve(
        display=False,
        fix_solution=solution,
        exclude_solutions=[solution],
        initial_solution=solution,
        callback=DummyCallback(),
    )
    printed = capfd.readouterr().out
    assert "" == printed


def test_solve_callback(capfd):
    """
    Tests if the callback in solve() is called.
    """

    rand_model = one_machine_with_setup()

    # No callback
    rand_model.solve(display=False)
    printed = capfd.readouterr().out
    assert "New solution found!" not in printed

    # With callback
    rand_model.solve(display=False, callback=DummyCallback())
    printed = capfd.readouterr().out
    assert "New solution found!" in printed


# Some solve tests in case of distributions:
# ==========================================
# TODO: Not sure whether this really is useful (but I had it before).
#   I think it is cleaner to test setting data and solving separately.
#   This is done now, so I perhaps do not need the tests below anymore.
#   But it does not hurt to have them, I guess.


@pytest.fixture
def base_model():
    """
    A small model with 1 job (with random due dates), 1 machine and 2 tasks.
    """

    rand_model = RandomModel()

    rv_due_date = CustomRV([0, 3], [0.5, 0.5])
    rand_job = rand_model.add_job(due_date=rv_due_date)
    job = rand_job.entity  # with due date set to 1
    machine = rand_model.add_machine()
    tasks = [rand_model.add_task(job=job) for _ in range(2)]

    for task, duration in zip(tasks, [1, 2], strict=True):
        rand_model.add_mode(task, machine, duration)

    rand_model.set_objective(weight_total_tardiness=1)
    yield rand_model
    rand_model.reset_rngs()  # reset RNGs after test


def test_solve(base_model):
    """
    Tests solve() with default data (due date = 1).
    """
    result = base_model.solve(display=False)
    assert result.objective == 2
    assert result.status.value == "Optimal"


def test_solve_quantile_1(base_model):
    """
    Tests solve() with 1-quantile data (due date = 3).
    """
    base_model.set_quantile_data(1)
    result = base_model.solve(display=False)
    assert result.objective == 0
    assert result.status.value == "Optimal"


def test_solve_quantile_low(base_model):
    """
    Tests solve() with low quantile data.
    """
    base_model.set_quantile_data(0)  # due date = -1
    result = base_model.solve(display=False)
    assert result.objective == 4
    assert result.status.value == "Optimal"

    base_model.set_quantile_data(0.01)  # due date = 0
    result = base_model.solve(display=False)
    assert result.objective == 3
    assert result.status.value == "Optimal"


def test_solve_mean(base_model):
    """
    Tests solve() with mean data (due date = 1).
    """
    base_model.set_random_data()  # change the default mean data
    base_model.set_mean_data()
    result = base_model.solve(display=False)
    assert result.objective == 2
    assert result.status.value == "Optimal"


def test_solve_random(base_model):
    """
    Tests solve() with random data multiple times.
    """
    rv = CustomRV([0, 3], [0.5, 0.5])
    due_dates = rv.rvs(5)
    for due_date in due_dates:
        base_model.set_random_data()
        result = base_model.solve(display=False)
        expected_objective = 3 - due_date
        assert result.objective == expected_objective
        assert result.status.value == "Optimal"


def test_solve_fix_solution(base_model):
    """
    Tests solve() with fix_solution().
    """
    result = base_model.solve(display=False)
    assert result.objective == 2
    assert result.status.value == "Optimal"

    fixed_solution = result.best
    base_model.set_quantile_data(1)  # due date = 3
    result = base_model.solve(display=False, fix_solution=fixed_solution)
    assert result.objective == 0
    assert result.status.value == "Optimal"


def test_quantile_and_mean_consecutive(base_model):
    """
    Tests consecutive calls of solve() with quantile and mean data, resp.
    """
    base_model.set_quantile_data(1)
    result = base_model.solve(display=False)
    assert result.objective == 0
    assert result.status.value == "Optimal"

    base_model.set_mean_data()
    result = base_model.solve(display=False)
    assert result.objective == 2
    assert result.status.value == "Optimal"


# TODO: add fix_solution() tests in case of random durations
# TODO: add fix_solution() tests in case of project scheduling?
