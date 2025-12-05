from unittest.mock import Mock

import pytest

from pyjobshop import Solution
from simpyjobshop import RandomModel, Simulator
from simpyjobshop.simheuristics.EliteSolution import EliteSolution


@pytest.fixture
def mock_solution():
    """Mocked PyJobShop Solution."""
    return Mock(spec=Solution)


@pytest.fixture
def mock_random_model():
    """Mocked RandomModel."""
    return Mock(spec=RandomModel)


def test_init_with_simulator(mock_solution, mock_random_model):
    """EliteSolution wraps the given solution and creates a Simulator."""
    elite = EliteSolution(mock_solution, mock_random_model)
    assert elite.solution is mock_solution
    assert isinstance(elite.simulator, Simulator)


def test_delegate_to_simulator(mock_solution, mock_random_model):
    """Test delegations to the simulator."""
    elite = EliteSolution(mock_solution, mock_random_model)

    sim_mock = Mock(spec=Simulator)
    sim_mock.mean = 1.5
    sim_mock.variance = 0.25
    sim_mock.num_sims = 7
    elite.simulator = sim_mock

    assert elite.mean == 1.5
    assert elite.variance == 0.25
    assert elite.num_sims == 7
    elite.simulate(5)
    sim_mock.simulate.assert_called_once_with(5)


def test_schedule(mock_solution, mock_random_model):
    """Check schedule property."""
    elite = EliteSolution(mock_solution, mock_random_model)
    mock_solution._schedule_per_resource = {0: [1, 2]}
    assert elite.schedule == {0: [1, 2]}


def test_metadata_is_stored(mock_solution, mock_random_model):
    """meta_data is kept on the EliteSolution instance."""
    meta = {"time_found": 1.23, "iteration": 5}
    elite = EliteSolution(mock_solution, mock_random_model, meta_data=meta)
    assert elite.meta_data == meta


def test_repr_without_simulations(mock_solution, mock_random_model):
    """
    String representation shows unsimulated state.

    Verifies that __repr__ indicates when no simulations have been
    run yet.
    """
    elite = EliteSolution(mock_solution, mock_random_model)
    elite.simulator = Mock(spec=Simulator)
    elite.simulator.num_sims = 0

    repr_str = repr(elite)
    assert "num_sims=0" in repr_str
    assert "not yet simulated" in repr_str


def test_repr_with_simulations(mock_solution, mock_random_model):
    """
    String representation shows simulation statistics.

    Verifies that __repr__ displays number of simulations, mean,
    and variance when simulations have been run.
    """
    elite = EliteSolution(mock_solution, mock_random_model)
    elite.simulator = Mock(spec=Simulator)
    elite.simulator.num_sims = 10
    elite.simulator.mean = 42.5
    elite.simulator.variance = 3.25

    repr_str = repr(elite)
    assert "num_sims=10" in repr_str
    assert "mean=42.50" in repr_str
    assert "variance=3.25" in repr_str
