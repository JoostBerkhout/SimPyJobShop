from simpyjobshop.simheuristics.config import RunConfig
from simpyjobshop.simheuristics.SimNearOptimum import (
    SimNearOptimum,
    SimNearOptimumConfig,
)
from tests.example_problems import one_random_machine

_RUN_CFG = RunConfig(time_limit=1, num_workers=1, use_wandb=False)


def _parse_obj(event_msg: str) -> float:
    """Extract objective value from a logged metric message."""
    return float(event_msg.split("=")[1].strip().split()[0])


def _get_logged_objectives(events: list) -> list[float]:
    """Extract all logged objective values from events."""
    obj_evts = [m for _, m in events if m.startswith("Metric: Objective")]
    return [_parse_obj(ev) for ev in obj_evts]


def _run_sim_near_optimum(
    det_repr: float | str = "mean",
    num_sims: int = 5,
    frac_final_sims: float = 0.0,
):
    rand_model = one_random_machine()
    cfg = SimNearOptimumConfig(
        det_repr=det_repr,
        num_sims=num_sims,
        max_size_elite_set=10,
        frac_budget_final_elites_sim=frac_final_sims,
    )
    simh = SimNearOptimum(cfg)
    best = simh.run(rand_model, _RUN_CFG, run_name="test_sim_near_optimum")
    return simh, best


def test_elites_and_best_objectives():
    """Best elite should have task order [0, 1] with objectives {3, 4}."""
    simh, best = _run_sim_near_optimum()
    elites = simh.elite_set
    assert len(elites) == 2
    sols = {tuple(elite.schedule[0]) for elite in elites}
    assert sols == {(0, 1), (1, 0)}
    for elite in elites:
        objs = set(elite.simulator.results._get_optimal_objectives())
        if elite.schedule[0] == [0, 1]:
            assert objs == {3, 4}
        else:
            assert objs == {13, 14}
    best_objs = set(best.simulator.results._get_optimal_objectives())
    assert best_objs == {3, 4}


def test_det_repr():
    """Test correct output for deterministic representations."""

    objectives_per_det_repr = {
        0.0: [2.0, 12.0],  # duration 0 for task 1
        0.5: [3.0, 13.0],  # duration 1 for task 1
        1.0: [4.0, 14.0],  # duration 2 for task 1
        "mean": [3.0, 13.0],  # duration 1 for task 1
    }

    for det_repr, objs in objectives_per_det_repr.items():
        simh, best = _run_sim_near_optimum(det_repr=det_repr)
        assert len(simh.elite_set) == 2
        sols = {tuple(elite.schedule[0]) for elite in simh.elite_set}
        assert sols == {(0, 1), (1, 0)}
        assert _get_logged_objectives(simh.logger.events) == objs


def test_num_sims():
    """Each elite should have exactly num_sims simulation results."""
    num_sims = 7
    simh, _ = _run_sim_near_optimum(num_sims=num_sims)
    for elite in simh.elite_set:
        assert elite.simulator.results.num_optimal == num_sims


def test_max_size_elite_set():
    """With max_size_elite_set=1, only the best elite is kept."""
    rand_model = one_random_machine()
    cfg = SimNearOptimumConfig(
        det_repr="mean",
        num_sims=5,
        max_size_elite_set=1,
        frac_budget_final_elites_sim=0.0,
    )
    simh = SimNearOptimum(cfg)
    best = simh.run(rand_model, _RUN_CFG, run_name="test_max_elite")
    assert len(simh.elite_set) == 1
    assert best.schedule[0] == [0, 1]


def test_break_event():
    """Logger should record break and infeasible events."""
    simh, _ = _run_sim_near_optimum()
    msgs = [m for _, m in simh.logger.events]
    assert any("Break search: no more solutions." in m for m in msgs)
    assert any("Infeasible" in m for m in msgs)


def test_final_sims_time_invested():
    """Final simulations should take at least the configured fraction."""
    frac_final_sims = 0.001
    simh, _ = _run_sim_near_optimum(frac_final_sims=frac_final_sims)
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
