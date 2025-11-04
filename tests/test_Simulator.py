import numpy as np

from simpyjobshop.DiscreteRV import CustomRV
from simpyjobshop.RandomModel import RandomModel
from simpyjobshop.Simulator import Simulator


def simple_random_model_with_job() -> RandomModel:
    """
    Simple RandomModel with 1 job with random due date.
    """

    rand_model = RandomModel()
    rv_due_date = CustomRV([0, 1], [0.5, 0.5])
    job = rand_model.add_job(due_date=rv_due_date)
    task = rand_model.add_task(job)
    machine = rand_model.add_machine()
    rand_model.add_mode(task=task, resources=machine, duration=1)
    rand_model.set_objective(weight_total_tardiness=1)

    return rand_model


def test_simulate():
    """
    Tests whether simulate works as expected.
    """
    model = simple_random_model_with_job()
    solution = model.solve(display=False).best

    simulator = Simulator(model, solution)
    simulator.simulate(10)
    results = simulator.results

    assert results.num_results == 10
    assert results.num_optimal == 10
    assert results.mean == 0.3  # Regression test

    # Get optimal objectives and check they're only 0s and 1s
    objectives = results._get_optimal_objectives()
    num_zeros = sum(objectives == 0)
    num_ones = sum(objectives == 1)
    assert num_zeros + num_ones == 10


def test_simulate_reproducibility_and_independence():
    """
    Tests whether simulate is reproducible.
    """

    # First simulation
    model1 = simple_random_model_with_job()
    solution1 = model1.solve(display=False).best
    simulator1 = Simulator(model1, solution1)
    simulator1.simulate(10)
    objectives1 = simulator1.results._get_optimal_objectives()

    # Second simulation
    model2 = simple_random_model_with_job()
    solution2 = model2.solve(display=False).best
    simulator2 = Simulator(model2, solution2)
    simulator2.simulate(20)
    objectives2 = simulator2.results._get_optimal_objectives()

    # First 10 simulations should be the same
    assert np.array_equal(objectives1, objectives2[:10])

    # Now ensure the first simulator gets the same # simulations
    simulator1.simulate(10)
    objectives1_extended = simulator1.results._get_optimal_objectives()
    assert np.array_equal(objectives1_extended, objectives2)


def test_simulate_time_limit():
    """
    Tests whether simulate works as expected.
    """
    model = simple_random_model_with_job()
    solution = model.solve(display=False).best

    simulator = Simulator(model, solution)

    # Allow for no simulation
    simulator.simulate(num_sims=10**10, time_limit=0)
    results = simulator.results
    assert results.num_results == 0

    # Allow for one simulation (init_time < time_limit < one simulation)
    simulator.simulate(num_sims=10**10, time_limit=0.00001)
    assert results.num_results == 1


def test_simulate_display(capfd):
    """
    Tests whether simulate with display works as expected.
    """

    model = simple_random_model_with_job()
    solution = model.solve(display=False).best
    simulator = Simulator(model, solution)

    # Default is no display
    simulator.simulate(1)
    printed = capfd.readouterr().out
    assert printed == ""

    # If display=False: no display
    simulator.simulate(1, display=False)
    printed = capfd.readouterr().out
    assert printed == ""

    # If display=True: display!
    simulator.simulate(1, display=True)
    printed = capfd.readouterr().out
    assert printed != ""


def test_simulate_num_workers(capfd):
    """
    Tests whether simulate with num_workers works as expected.
    """

    model = simple_random_model_with_job()
    solution = model.solve(display=False).best

    # Simulate with 1 worker
    simulator = Simulator(model, solution)
    simulator.simulate(1, num_workers=1, display=True)
    printed = capfd.readouterr().out
    assert "num_workers: 1" in printed

    # Simulate with 2 workers
    simulator = Simulator(model, solution)
    simulator.simulate(1, num_workers=2, display=True)
    printed = capfd.readouterr().out
    assert "num_workers: 2" in printed
