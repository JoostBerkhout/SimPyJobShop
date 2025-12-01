import time
from unittest.mock import Mock

import pytest

from pyjobshop import Solution
from simpyjobshop import RandomModel
from simpyjobshop.simheuristics.EliteSet import EliteSet
from simpyjobshop.simheuristics.EliteSolution import EliteSolution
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
def mock_random_model():
    """Fixture for creating a mock RandomModel object."""
    return Mock(spec=RandomModel)


@pytest.fixture
def elite_set():
    """Fixture for initializing EliteSet."""
    return EliteSet()


def _make_elite(solution, random_model, mean: float = 0, num_sims: int = 10):
    """Helper to create an EliteSolution with a mocked simulator state."""
    elite = EliteSolution(
        solution=solution, random_model=random_model, meta_data={"test": 1}
    )
    sim_mock = Mock(spec=Simulator)
    sim_mock.mean = mean
    sim_mock.num_sims = num_sims
    elite.simulator = sim_mock
    return elite


def test_add_solution(elite_set, mock_solution, mock_random_model):
    """Test adding an elite solution to the set."""
    elite = _make_elite(mock_solution, mock_random_model, mean=42.0)
    assert len(elite_set) == 0
    elite_set.add(elite)
    assert len(elite_set) == 1
    assert elite_set[0] is elite


def test_remove_worst_mean_solution(elite_set, mock_random_model):
    """Remove the solution with the largest mean from the elite set.

    Verifies that the solution with the worst (largest) mean value is
    removed and that calling on an empty set is a no-op.
    """
    # Empty set: should not raise or modify anything
    elite_set.remove_worst_mean_solution()
    assert len(elite_set) == 0

    # Build three elite solutions with different means
    means = [10.0, 20.0, 15.0]
    for m in means:
        elite = _make_elite(Mock(spec=Solution), mock_random_model, mean=m)
        elite_set.add(elite)

    assert len(elite_set) == 3

    # Remove worst (mean = 20.0)
    elite_set.remove_worst_mean_solution()
    remaining_means = sorted(sol.mean for sol in elite_set)
    assert remaining_means == [10.0, 15.0]


def test_keep_top_n(elite_set, mock_random_model):
    """Keep only the top-n elite solutions based on mean objective."""
    # Create five elites with different means (lower is better)
    means = [50.0, 40.0, 30.0, 20.0, 10.0]
    for m in means:
        elite = _make_elite(Mock(spec=Solution), mock_random_model, mean=m)
        elite_set.add(elite)

    assert len(elite_set) == 5

    # Keep top 3 (best = smallest mean)
    elite_set.keep_top_n(3)
    assert len(elite_set) == 3
    remaining_means = sorted(sol.mean for sol in elite_set)
    assert remaining_means == [10.0, 20.0, 30.0]

    # Calling again with same n should be a no-op
    elite_set.keep_top_n(3)
    remaining_means = sorted(sol.mean for sol in elite_set)
    assert remaining_means == [10.0, 20.0, 30.0]

    # Keep top 1
    elite_set.keep_top_n(1)
    assert len(elite_set) == 1
    assert elite_set[0].mean == 10.0


def test_get_best_mean_solution(elite_set, mock_random_model):
    """Return the elite solution with the smallest mean value."""
    means = [30.0, 10.0, 20.0]
    elites = []
    for m in means:
        elite = _make_elite(Mock(spec=Solution), mock_random_model, mean=m)
        elite_set.add(elite)
        elites.append(elite)

    best = elite_set.get_best_mean_solution()
    assert best is not None
    assert best.mean == 10.0
    assert best in elites


def test_get_worst_mean_solution(elite_set, mock_random_model):
    """Return the elite solution with the largest mean value."""
    means = [30.0, 10.0, 20.0]
    elites = []
    for m in means:
        elite = _make_elite(Mock(spec=Solution), mock_random_model, mean=m)
        elite_set.add(elite)
        elites.append(elite)

    worst = elite_set.get_worst_mean_solution()
    assert worst is not None
    assert worst.mean == 30.0
    assert worst in elites


def test_is_new_schedule(elite_set, mock_random_model):
    """Check that schedules are detected as new or duplicate."""
    # Mock two solutions with different schedules
    solution1 = Mock(spec=Solution)
    solution2 = Mock(spec=Solution)

    # Explicitly set cached schedules to avoid relying on SimCPModel
    solution1._schedule_per_resource = {0: [1, 2]}
    solution2._schedule_per_resource = {0: [3, 4]}

    # First, ensure set is empty so any schedule is new.
    assert elite_set.is_new_schedule(solution1) is True

    # Add elite with schedule for solution1
    elite1 = _make_elite(solution1, mock_random_model, mean=10.0)
    elite_set.add(elite1)

    # Now schedule of solution1 is not new, but solution2 still is
    assert elite_set.is_new_schedule(solution1) is False
    assert elite_set.is_new_schedule(solution2) is True


def test_str_representation(capsys, elite_set, mock_random_model):
    """str(elite_set) returns a short human-readable summary."""
    solution = Mock(spec=Solution)
    elite = _make_elite(solution, mock_random_model, mean=12.5)
    elite.simulator.variance = 3.0
    elite_set.add(elite)

    summary_str = str(elite_set)

    assert "Elite Set:" in summary_str
    assert f"Solution id: {id(solution)}" in summary_str
    assert "Num sims: 10" in summary_str
    assert "Mean: 12.50" in summary_str
    assert "Var: 3.00" in summary_str
    assert "Meta: {'test': 1}" in summary_str


def test_simulate_to_num_sims(elite_set, mock_random_model):
    """Simulate elites up to a target number of simulations."""
    # Create two elites with different current num_sims
    elite1 = _make_elite(Mock(spec=Solution), mock_random_model, num_sims=2)
    elite2 = _make_elite(Mock(spec=Solution), mock_random_model, num_sims=5)

    elite_set.add(elite1)
    elite_set.add(elite2)

    # Target higher than both: simulate both
    elite_set.simulate_to_num_sims(7)
    elite1.simulator.simulate.assert_called_once()
    elite2.simulator.simulate.assert_called_once()
    args1, kwargs1 = elite1.simulator.simulate.call_args
    args2, kwargs2 = elite2.simulator.simulate.call_args
    assert args1[0] == 5  # 7 - 2
    assert args2[0] == 2  # 7 - 5

    # Calling again with lower target should not trigger additional sims
    elite1.simulator.simulate.reset_mock()
    elite2.simulator.simulate.reset_mock()
    elite_set.simulate_to_num_sims(2)
    elite1.simulator.simulate.assert_not_called()
    elite2.simulator.simulate.assert_not_called()


def test_simulate_to_time_limit(elite_set, mock_random_model):
    """Simulate elites until a time limit is reached approximately.

    TODO: This test is somewhat flaky due to timing variations.
    """
    elite1 = _make_elite(Mock(spec=Solution), mock_random_model, num_sims=5)
    elite2 = _make_elite(Mock(spec=Solution), mock_random_model, num_sims=3)

    def simulate_sleep(num):
        time.sleep(num * 0.01)
        return None

    elite1.simulator.simulate.side_effect = simulate_sleep
    elite2.simulator.simulate.side_effect = simulate_sleep

    elite_set.add(elite1)
    elite_set.add(elite2)

    start = time.time()
    elite_set.simulate_to_time_limit(0.06)
    duration = time.time() - start

    # Two rounds possible: once to 6, once more before time limit
    assert duration >= 0.06
    assert elite1.simulator.simulate.call_count == 2
    assert elite2.simulator.simulate.call_count == 2

    # Calling again with zero time limit should not trigger additional sims
    elite_set.simulate_to_time_limit(0)
    assert elite1.simulator.simulate.call_count == 2
    assert elite2.simulator.simulate.call_count == 2

    # Calling with small time limit should trigger once extra
    elite_set.simulate_to_time_limit(0.001)
    assert elite1.simulator.simulate.call_count == 3
    assert elite2.simulator.simulate.call_count == 3


def test_all_simulated(elite_set, mock_random_model):
    """all_simulated is true iff all elites have num_sims > 0."""
    # Empty set: vacuously true
    assert elite_set.all_simulated() is True

    # One elite with zero simulations
    elite1 = _make_elite(Mock(spec=Solution), mock_random_model, num_sims=0)
    elite_set.add(elite1)
    assert elite_set.all_simulated() is False

    # Add another fully simulated elite
    elite2 = _make_elite(Mock(spec=Solution), mock_random_model, num_sims=5)
    elite_set.add(elite2)
    assert elite_set.all_simulated() is False

    # Update first elite to have simulations as well
    elite1.simulator.num_sims = 3
    assert elite_set.all_simulated() is True


def test_get_best_mean_solution_empty(elite_set):
    """On empty set, best solution is None."""
    assert elite_set.get_best_mean_solution() is None


def test_get_worst_mean_solution_empty(elite_set):
    """On empty set, worst solution is None."""
    assert elite_set.get_worst_mean_solution() is None


def test_str_representation_empty(elite_set):
    """Empty set string should clearly indicate emptiness."""
    assert str(elite_set) == "Elite Set: (empty)"
