from simpyjobshop.SAAModel import SAAModel
from simpyjobshop.solvers.ortools import SimCPModel
from tests.example_problems import one_random_machine_for_saa

find_schedule_per_resource = SimCPModel.find_schedule_per_resource


def test_add_scenario():
    """
    Tests adding scenarios one at a time with different quantiles.
    Verifies that the SAA model accumulates scenarios and optimizes over all.
    """

    rand_model = one_random_machine_for_saa()
    saa_model = SAAModel()

    # Part 1: Add scenario 1
    rand_model.set_quantile_data(0.01)  # Gives duration task2 = 3
    saa_model.add_scenario(rand_model)
    result = saa_model.solve(display=False)
    schedule = find_schedule_per_resource(result.best)
    assert schedule[0] == [0, 1]
    assert result.objective == 4

    # Part 2: Add scenario 2
    rand_model.set_quantile_data(1)  # Gives duration task2 = 4
    saa_model.add_scenario(rand_model)
    result = saa_model.solve(display=False)
    schedule = find_schedule_per_resource(result.best)
    assert schedule[0] == [1, 0]
    assert result.objective == 14

    # Part 3: Add scenario 1 again
    rand_model.set_quantile_data(0.01)  # Gives duration task2 = 3
    saa_model.add_scenario(rand_model)
    result = saa_model.solve(display=False)
    schedule = find_schedule_per_resource(result.best)
    assert schedule[0] == [0, 1]
    assert result.objective == 19


def test_add_scenario_samples_at_once():
    """
    Tests adding multiple sampled scenarios at once using add_scenario_samples.
    Verifies the aggregated objective matches expectations from all samples.
    """

    rand_model = one_random_machine_for_saa()
    saa_model = SAAModel()

    # I know the first samples for duration task2 are 3, 2 and 2:
    # (see also Part 3 of test_add_scenario())
    saa_model.add_scenario_samples(rand_model, N=3)
    result = saa_model.solve(display=False)
    schedule = find_schedule_per_resource(result.best)
    assert schedule[0] == [0, 1]
    assert result.objective == 19


def test_add_scenario_samples_twice():
    """
    Tests adding sampled scenarios in multiple batches.
    Verifies that scenarios accumulate correctly across multiple calls.
    """

    rand_model = one_random_machine_for_saa()
    saa_model = SAAModel()

    # Adding two samples leads to Part 2 of test_add_scenario()
    saa_model.add_scenario_samples(rand_model, N=2)
    result = saa_model.solve(display=False)
    schedule = find_schedule_per_resource(result.best)
    assert schedule[0] == [1, 0]
    assert result.objective == 14

    # Adding another sample leads to Part 3 of test_add_scenario()
    saa_model.add_scenario_samples(rand_model, N=1)
    result = saa_model.solve(display=False)
    schedule = find_schedule_per_resource(result.best)
    assert schedule[0] == [0, 1]
    assert result.objective == 19


def test_saa_model_exclude_best_solution():
    """
    Tests solving SAA model while excluding the best solution.
    Verifies that the solver finds the second-best solution excluding the best.
    """

    rand_model = one_random_machine_for_saa()
    saa_model = SAAModel()

    # Adding three samples at once leads to Part 3 of test_add_scenario()
    saa_model.add_scenario_samples(rand_model, N=3)
    best_solution = saa_model.solve(display=False).best

    # Now exclude the best and resolve to verify we get the 2nd best
    result = saa_model.solve(display=False, exclude_solutions=[best_solution])
    schedule = find_schedule_per_resource(result.best)
    assert schedule[0] == [1, 0]
    assert result.objective == 20
