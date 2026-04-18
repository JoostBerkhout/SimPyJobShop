from simpyjobshop.simheuristics.config import RunConfig
from simpyjobshop.simheuristics.StandardSimheuristic import (
    StandardSimheuristic,
    StandardSimheuristicConfig,
)
from tests.example_problems import one_random_machine_one_job
from tests.simheuristics.helpers import get_logged_objectives

_RUN_CFG = RunConfig(time_limit=1, num_workers=1, use_wandb=False)


def _run_standard_simheuristic(
    det_repr: float | str = "mean",
    num_sims: int = 5,
    max_size_elite_set: int | None = 10,
    frac_final_sims: float = 0.0,
):
    rand_model = one_random_machine_one_job()
    cfg = StandardSimheuristicConfig(
        det_repr=det_repr,
        num_sims=num_sims,
        max_size_elite_set=max_size_elite_set,
        frac_budget_final_elites_sim=frac_final_sims,
    )
    simh = StandardSimheuristic(cfg)
    best = simh.run(rand_model, _RUN_CFG, run_name="test_std_simh")
    return simh, best


def test_single_elite_found():
    """Only one solution exists, so exactly one elite is found."""
    simh, best = _run_standard_simheuristic()
    assert len(simh.elite_set) == 1
    assert best is not None
    assert best.schedule[0] == [0]


def test_det_repr():
    """Test correct objective for different deterministic representations."""

    objectives_per_det_repr = {
        0.0: [0.0],  # duration 0 for task
        0.5: [1.0],  # duration 1 for task
        1.0: [2.0],  # duration 2 for task
        "mean": [1.0],  # mean duration 1 for task
    }

    for det_repr, objs in objectives_per_det_repr.items():
        simh, _ = _run_standard_simheuristic(det_repr=det_repr)
        assert get_logged_objectives(simh.logger.events) == objs


def test_num_sims():
    """Elite should have exactly num_sims simulation results."""
    num_sims = 7
    simh, _ = _run_standard_simheuristic(num_sims=num_sims)
    for elite in simh.elite_set:
        assert elite.simulator.results.num_optimal == num_sims


def test_max_size_elite_set_zero():
    """With max_size_elite_set=0, elite set remains empty."""
    simh, best = _run_standard_simheuristic(max_size_elite_set=0)
    assert len(simh.elite_set) == 0
    assert best is None


def test_simulated_objectives():
    """Simulated objectives should be {1, 2} (the two possible durations)."""
    simh, best = _run_standard_simheuristic()
    objs = set(best.simulator.results._get_optimal_objectives())
    assert objs == {1, 2}


def test_final_sims_time_invested():
    """Final simulations should take at least the configured fraction."""
    frac_final_sims = 0.001
    simh, _ = _run_standard_simheuristic(frac_final_sims=frac_final_sims)
    events = simh.logger.events
    start_final_sims = None
    end_final_sims = None
    for time, msg in events:
        if msg == "Start final simulations of elite set.":
            start_final_sims = time
        elif msg == "Final simulations elite set completed.":
            end_final_sims = time
    assert start_final_sims is not None and end_final_sims is not None
    dur = end_final_sims - start_final_sims
    expected = frac_final_sims * _RUN_CFG.time_limit
    assert dur >= expected
