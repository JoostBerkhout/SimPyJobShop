import time
from unittest.mock import ANY, Mock

import pytest

from pyjobshop import Solution
from simpyjobshop.simheuristics.EliteSet import EliteSet
from simpyjobshop.Simulator import Simulator


@pytest.fixture
def mock_solution():
    """Fixture for creating a mock Solution object."""
    return Mock(spec=Solution)


@pytest.fixture
def mock_simulator():
    """Fixture for creating a mock Simulator object."""
    simulator = Mock(spec=Simulator)
    simulator.num_sims = 3.0
    simulator.mean = 50.0
    simulator.variance = 10.0
    return simulator


@pytest.fixture
def elite_set():
    """Fixture for initializing EliteSet."""
    return EliteSet()


def test_add_solution(elite_set, mock_solution, mock_simulator):
    """Test adding a solution."""
    schedule = {0: [1, 2], 1: [3]}
    assert elite_set.is_new_schedule(schedule)
    elite_set.add(
        mock_solution, mock_simulator, objective=25.0, schedule=schedule
    )
    assert not elite_set.is_new_schedule(schedule)
    assert len(elite_set) == 1
    assert elite_set[0].schedule == schedule
    assert elite_set[0].objective == 25.0
    assert elite_set[0].simulator == mock_simulator


def test_keep_top_n(elite_set):
    """Test keeping the top N solutions."""
    # Create multiple solutions with different objectives
    for i in range(5):
        solution = Mock(spec=Solution)
        simulator = Mock(spec=Simulator)
        simulator.mean = 50.0 - i  # Lower mean is better
        simulator.num_sims = 10
        elite_set.add(solution, simulator, 10, {0: [0, 1]})

    assert len(elite_set) == 5

    # Keep top 3 solutions
    elite_set.keep_top_n(3)
    assert len(elite_set) == 3

    # Check that the solutions with the lowest mean remain
    remaining_means = [sol.simulator.mean for sol in elite_set]
    assert sorted(remaining_means) == [46.0, 47.0, 48.0]  # Lowest means

    # Keep top 3 solutions (nothing should happen)
    elite_set.keep_top_n(3)
    assert len(elite_set) == 3
    remaining_means = [sol.simulator.mean for sol in elite_set]
    assert sorted(remaining_means) == [46.0, 47.0, 48.0]  # Lowest means

    # Keep top 2 solutions
    elite_set.keep_top_n(2)
    assert len(elite_set) == 2
    remaining_means = [sol.simulator.mean for sol in elite_set]
    assert sorted(remaining_means) == [46.0, 47.0]  # Lowest means


def test_get_best_solution(elite_set, mock_solution, mock_simulator):
    """Test retrieving the best solution."""
    best_solution = Mock(spec=Solution)
    best_simulator = Mock(spec=Simulator)
    best_simulator.mean = 10.0  # Best mean
    best_simulator.num_sims = 10

    # Add non-optimal solutions
    for i in range(3):
        solution = Mock(spec=Solution)
        simulator = Mock(spec=Simulator)
        simulator.mean = 11.0 + i  # Higher mean is worse
        simulator.num_sims = 10
        elite_set.add(solution, simulator, 10.0, {0: [0, 1]})

    # Add the best solution
    elite_set.add(best_solution, best_simulator, 5.0, {0: [0, 1]})

    assert elite_set.get_best_mean_solution().solution == best_solution


def test_get_worst_solution(elite_set, mock_solution, mock_simulator):
    """Test retrieving the worst solution."""
    for i in range(3):
        solution = Mock(spec=Solution)
        simulator = Mock(spec=Simulator)
        simulator.mean = 11.0 + i  # Higher mean is worse
        simulator.num_sims = 10
        elite_set.add(solution, simulator, 10.0, {0: [0, 1]})

    worst_solution = elite_set.get_worst_mean_solution().solution

    assert worst_solution == solution


def test_is_new_schedule(elite_set, mock_solution, mock_simulator):
    """Test checking if a schedule is new."""
    schedule = {0: [1, 2], 1: [3]}
    elite_set.add(mock_solution, mock_simulator, 25.0, schedule)

    new_schedule = {0: [2, 3], 1: [4]}
    assert elite_set.is_new_schedule(new_schedule) is True

    duplicate_schedule = {0: [1, 2], 1: [3]}
    assert elite_set.is_new_schedule(duplicate_schedule) is False


def test_print_summary(capsys, elite_set, mock_solution, mock_simulator):
    """Test the print_summary method."""
    schedule = {0: [1, 2], 1: [3]}
    elite_set.add(
        mock_solution,
        mock_simulator,
        25.0,
        schedule,
        metadata={"key": "value"},
    )

    elite_set.print_summary()
    captured = capsys.readouterr()

    assert "Elite Set:" in captured.out
    assert "Objective: 25.00" in captured.out
    assert "'key': 'value'" in captured.out
    assert "Mean: 50.00" in captured.out
    assert "Var: 10.00" in captured.out


def test_simulate_to_num_sims(elite_set, mock_solution, mock_simulator):
    """Test the simulate_to_num_sims method."""

    # Set up the elite solutions with a mock simulator
    schedule = {0: [1, 2], 1: [3]}
    elite_set.add(mock_solution, mock_simulator, 25.0, schedule)

    # Run the simulation with no time limit
    num_sims = 5
    elite_set.simulate_to_num_sims(num_sims)

    # Verify the simulator's simulate method is called with correct arguments
    assert mock_simulator.simulate.call_count == 1
    extra_sims = num_sims - mock_simulator.num_sims
    assert mock_simulator.simulate.call_args[0][0] == extra_sims
    assert mock_simulator.simulate.call_args[0][1] is None  # No time limit

    # Test that simulation stops if time limit is reached
    time_limit = 0.0  # no time for simulation
    elite_set.simulate_to_num_sims(num_sims, time_limit)
    assert mock_simulator.simulate.call_count == 1

    # Test that nothing is simulated for small num_sims
    num_sims = 1
    elite_set.simulate_to_num_sims(num_sims)
    assert mock_simulator.simulate.call_count == 1

    # Let's add another solution
    second_solution = Mock(spec=Solution)
    second_simulator = Mock(spec=Simulator)
    second_simulator.num_sims = 10
    second_simulator.mean = 40.0
    second_simulator.variance = 5.0
    schedule2 = {0: [4, 5], 1: [6]}
    elite_set.add(
        second_solution, second_simulator, objective=30.0, schedule=schedule2
    )

    # Simulate till 10 so that only the first solution is simulated
    num_sims = 10
    assert mock_simulator.simulate.call_count == 1
    elite_set.simulate_to_num_sims(num_sims)
    assert mock_simulator.simulate.call_count == 2
    assert second_simulator.simulate.call_count == 0

    # Simulate till 15 so that both are simulated
    num_sims = 15
    elite_set.simulate_to_num_sims(num_sims)
    assert mock_simulator.simulate.call_count == 3
    assert second_simulator.simulate.call_count == 1

    # Simulate till 2 so that both are not simulated
    num_sims = 2
    elite_set.simulate_to_num_sims(num_sims)
    assert mock_simulator.simulate.call_count == 3
    assert second_simulator.simulate.call_count == 1


def test_sim_to_time_limit(elite_set):
    """Test the simulate_to_time_limit method."""

    # Create two solutions with different initial simulation counts
    solution1 = Mock(spec=Solution)
    simulator1 = Mock(spec=Simulator)
    simulator1.num_sims = 10
    simulator1.mean = 45.0
    simulator1.variance = 5.0

    solution2 = Mock(spec=Solution)
    simulator2 = Mock(spec=Simulator)
    simulator2.num_sims = 7
    simulator2.mean = 40.0
    simulator2.variance = 4.0

    # Use simulate mock that sleeps to simulate time passing
    def simulate_mock(num, time_limit=None):
        time.sleep(num * 0.05)
        return None

    simulator1.simulate.side_effect = simulate_mock
    simulator2.simulate.side_effect = simulate_mock

    elite_set.add(solution1, simulator1, 25.0, {0: [1, 2]})
    elite_set.add(solution2, simulator2, 30.0, {0: [3, 4]})

    # Test 1: Only time to simulate the second solution 3 times
    start_time = time.time()
    elite_set.simulate_to_time_limit(0.15)
    duration = time.time() - start_time

    assert simulator1.simulate.call_count == 0
    simulator2.simulate.assert_called_once_with(3, ANY)

    # Test 2: Check time limit
    assert 0.15 <= duration <= 0.2

    # Test 3: Check whether both solutions get simulated
    simulator2.num_sims = 10
    start_time = time.time()
    elite_set.simulate_to_time_limit(0.1)
    duration = time.time() - start_time

    simulator1.simulate.assert_called_once_with(1, ANY)
    second_call_args = simulator2.simulate.call_args_list[1][0]
    assert second_call_args == (1, ANY)

    # Test 4: Check time limit
    assert 0.1 <= duration <= 0.15


# @pytest.mark.slow  # add keyword "not slow" to pytest to ignore this
# def test_parallel_simulate_to_num_sims():
#     """
#     Tests parallel_simulate_to_num_sims for one-machine problem with 10 jobs.
#     """
#
#     # Create a model
#     problem = OneMachineTenJobs()
#     data_generator = problem.build_data_generator()
#     data = data_generator.quantile(0.7)
#     model = problem.concrete_model(data)
#
#     # Solve the problem with a callback for solution generation
#     num_sims = 2
#     callback = SolutionCallback(problem, num_sims=num_sims)
#     model.solve(callback=callback, display=False, num_workers=1)
#     solutions: EliteSet = callback.solutions
#
#     # Run parallel simulation to a fixed number of simulations
#     solutions.parallel_simulate_to_num_sims(5, num_workers=8)
#     solutions.parallel_simulate_to_num_sims(8, num_workers=8)
#
#     # Redo the experiment with serial simulation
#     callback = SolutionCallback(problem, num_sims=num_sims)
#     model.solve(callback=callback, display=False, num_workers=1)
#     solutions_2: EliteSet = callback.solutions
#     solutions_2.simulate_to_num_sims(5)
#     solutions_2.simulate_to_num_sims(8)
#
#     # Test whether simulation results coincide
#     for sol_1, sol_2 in zip(solutions, solutions_2, strict=False):
#         assert sol_1.solution == sol_2.solution
#         assert sol_1.simulator.results == sol_2.simulator.results
#
#
# @pytest.mark.slow  # add keyword "not slow" to pytest to ignore this
# def test_parallel_simulate_to_time_limit():
#     """
#     Tests parallel_simulate_to_time_limit for one-machine problem with
#     10 jobs.
#     """
#
#     # Create a model
#     problem = OneMachineTenJobs()
#     data_generator = problem.build_data_generator()
#     data = data_generator.quantile(0.7)
#     model = problem.concrete_model(data)
#
#     # Solve the problem with a callback for solution generation
#     num_sims = 2
#     callback = SolutionCallback(problem, num_sims=num_sims)
#     model.solve(callback=callback, display=False, num_workers=1)
#     solutions: EliteSet = callback.solutions
#
#     # Run parallel simulation to a time limit
#     time_limit = 2
#     approx_setup_time_process_map = 7
#     start_time = time.time()
#     solutions.parallel_simulate_to_time_limit(time_limit, num_workers=8)
#     elapsed_time = time.time() - start_time
#     assert elapsed_time <= time_limit + approx_setup_time_process_map
#
#     # Simulate all elites till max num of simulations
#     max_num_sims = max(sol.simulator.num_sims for sol in solutions)
#     solutions.simulate_to_num_sims(max_num_sims)
#
#     # Redo the experiment with serial simulation
#     callback = SolutionCallback(problem, num_sims=num_sims)
#     model.solve(callback=callback, display=False, num_workers=1)
#     solutions_2: EliteSet = callback.solutions
#     solutions_2.simulate_to_num_sims(max_num_sims)
#
#     # Test whether simulation results coincide
#     for sol_1, sol_2 in zip(solutions, solutions_2, strict=False):
#         assert sol_1.solution == sol_2.solution
#         assert sol_1.simulator.results == sol_2.simulator.results
