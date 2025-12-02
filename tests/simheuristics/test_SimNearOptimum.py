from simpyjobshop.simheuristics.config import RunConfig
from simpyjobshop.simheuristics.SimNearOptimum import (
    SimNearOptimum,
    SimNearOptimumConfig,
)
from tests.example_problems import one_random_machine


def _run_sim_near_optimum(frac_final_sims: float = 0.0):
    rand_model = one_random_machine()
    time_limit = 1
    cfg = SimNearOptimumConfig(
        det_repr="mean",
        num_sims=5,
        max_size_elite_set=10,
        frac_budget_final_elites_sim=frac_final_sims,
    )
    run_cfg = RunConfig(time_limit=time_limit, num_workers=1, use_wandb=False)
    simh = SimNearOptimum(cfg)
    best = simh.run(rand_model, run_cfg, run_name="test_sim_near_optimum")
    return simh, best, time_limit


def test_elites_and_best_objectives():
    simh, best, _ = _run_sim_near_optimum()
    elites = simh.elite_set
    assert len(elites) == 2
    for elite in elites:
        order = elite.schedule[0]
        objs = set(elite.simulator.results._get_optimal_objectives())
        if order == [0, 1]:
            assert objs == {3, 4}
        elif order == [1, 0]:
            assert objs == {13, 14}
        else:
            raise AssertionError(f"Unexpected elite order: {order}")
    best_objs = set(best.simulator.results._get_optimal_objectives())
    assert best_objs == {3, 4}


def test_objective_logs_order():
    simh, _, _ = _run_sim_near_optimum()
    events = simh.logger.events
    obj_evts = [m for _, m in events if m.startswith("Metric: Objective")]

    def _get_metric_value(msg: str) -> float:
        right_part = msg.split("=")[1].strip()
        return float(right_part.split(" ")[0])

    objectives = [_get_metric_value(m) for m in obj_evts]
    assert objectives == [3.0, 13.0]


def test_break_event():
    simh, _, _ = _run_sim_near_optimum()
    events = simh.logger.events
    msgs = [m for _, m in events]
    assert any("Break search: no more solutions." in m for m in msgs)
    assert any("Infeasible" in m for m in msgs)


def test_final_sims_time_invested():
    frac_final_sims = 0.001
    simh, _, time_limit = _run_sim_near_optimum(frac_final_sims)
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
    expected = frac_final_sims * time_limit
    assert dur >= expected
