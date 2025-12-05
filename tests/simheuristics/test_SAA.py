from simpyjobshop.simheuristics.config import RunConfig
from simpyjobshop.simheuristics.SAA import SAA, SAAConfig
from simpyjobshop.solvers.ortools import SimCPModel
from tests.example_problems import one_random_machine_for_saa

find_schedule_per_resource = SimCPModel.find_schedule_per_resource


def test_saa():
    """
    Tests that SAA creates a valid elite solution.

    Verifies that SAA samples scenarios, optimizes over them jointly,
    and creates an elite solution with the correct number of
    simulations matching the number of scenarios.
    """
    rand_model = one_random_machine_for_saa()

    # Create and run SAA
    num_scenarios = 3
    saa_cfg = SAAConfig(num_scenarios=num_scenarios)
    run_cfg = RunConfig(time_limit=10, num_workers=1, use_wandb=False)
    saa = SAA(saa_cfg)
    elite = saa.run(rand_model, run_cfg, run_name="test_saa")
    schedule = find_schedule_per_resource(elite.solution)

    assert schedule[0] == [0, 1]
    # The SAA objective just adds up the scenario objectives:
    # (and simulating the elite should give the same scenarios)
    assert elite.mean * num_scenarios == 19
    assert elite.num_sims == num_scenarios
    assert elite.meta_data["objective"] == 19
