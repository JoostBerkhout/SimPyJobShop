import pytest

from simpyjobshop.SAAModel import SAAModel
from simpyjobshop.solvers.ortools import SimCPModel
from tests.example_problems import euro_25_example, one_random_machine_for_saa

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


def test_set_objective_raises_for_makespan():
    """
    Tests that set_objective raises NotImplementedError for makespan.
    """
    saa_model = SAAModel()

    msg = "Makespan objective is not supported"
    with pytest.raises(NotImplementedError, match=msg):
        saa_model.set_objective(weight_makespan=1)


def test_set_objective_raises_for_max_tardiness():
    """
    Tests that set_objective raises NotImplementedError for max_tardiness.
    """
    saa_model = SAAModel()

    msg = "Max tardiness objective is not supported"
    with pytest.raises(NotImplementedError, match=msg):
        saa_model.set_objective(weight_max_tardiness=1)


def test_set_objective_works_for_additive_objectives():
    """
    Tests that set_objective works correctly for additive objectives.
    """
    saa_model = SAAModel()

    # These should work fine
    obj = saa_model.set_objective(
        weight_tardy_jobs=1,
        weight_total_tardiness=2,
        weight_total_flow_time=3,
        weight_total_earliness=4,
        weight_total_setup_time=5,
    )

    assert obj.weight_tardy_jobs == 1
    assert obj.weight_total_tardiness == 2
    assert obj.weight_total_flow_time == 3
    assert obj.weight_total_earliness == 4
    assert obj.weight_total_setup_time == 5
    assert obj.weight_makespan == 0
    assert obj.weight_max_tardiness == 0


def test_linking_to_core_scenario():
    """
    Tests that scenario tasks and schedules are correctly linked to the core.
    Verifies mode offsets, resource assignments, and schedule consistency.
    """
    rand_model = euro_25_example()
    saa_model = SAAModel()

    num_scenarios = 5
    num_tasks = len(rand_model.tasks)
    num_modes = len(rand_model.modes)
    num_resources = len(rand_model.resources)

    saa_model.add_scenario_samples(rand_model, N=num_scenarios)
    result = saa_model.solve(display=False)
    solution = result.best

    # Verify that each scenario's tasks are correctly linked to core tasks
    core_tasks = solution.tasks[:num_tasks]
    for task_idx, core_task in enumerate(core_tasks):
        for scenario_idx in range(1, num_scenarios):
            scenario_task = solution.tasks[scenario_idx * num_tasks + task_idx]

            # Mode offset should match scenario index
            mode_offset = scenario_idx * num_modes
            assert scenario_task.mode == mode_offset + core_task.mode

            # Resources should be offset by scenario index
            res_offset = scenario_idx * num_resources
            expected_resources = [res_offset + r for r in core_task.resources]
            assert scenario_task.resources == expected_resources

    # Verify that schedules maintain the same ordering across scenarios
    schedules = find_schedule_per_resource(solution)
    for resource_idx in range(num_resources):
        core_schedule = schedules[resource_idx]
        for scenario_idx in range(1, num_scenarios):
            res_offset = scenario_idx * num_resources
            scenario_schedule = schedules[res_offset + resource_idx]
            task_offset = scenario_idx * num_tasks
            expected_schedule = [
                task_offset + task_idx for task_idx in core_schedule
            ]
            assert scenario_schedule == expected_schedule
            print(resource_idx, scenario_idx, core_schedule, scenario_schedule)
