import pytest

from simpyjobshop.simheuristics.config import RunConfig
from simpyjobshop.simheuristics.SimLastHeuristic import (
    SimLastHeuristic,
    SimLastHeuristicConfig,
)
from tests.example_problems import one_random_machine

_RUN_CFG = RunConfig(time_limit=0.3, num_workers=1, use_wandb=False)


def _run_sim_last(
    det_repr: float | str = "mean",
    max_size_elite_set: int | None = 10,
    frac_final_sims: float = 0.0,
):
    rand_model = one_random_machine()
    cfg = SimLastHeuristicConfig(
        det_repr=det_repr,
        max_size_elite_set=max_size_elite_set,
        frac_budget_final_elites_sim=frac_final_sims,
    )
    simh = SimLastHeuristic(cfg)
    best = simh.run(rand_model, _RUN_CFG, run_name="test_sim_last")
    return simh, best


def _final_sim_dur(events: list[tuple[float, str]]) -> float:
    """Return duration between final simulation start and end logs."""
    start = None
    end = None
    for time, msg in events:
        if msg == "Start final simulations of elite set.":
            start = time
        elif msg == "Final simulations elite set completed.":
            end = time
    assert start is not None and end is not None
    return end - start


@pytest.mark.parametrize(
    "det_repr, expected_objective",
    [
        (0.0, 2.0),
        (0.5, 3.0),
        (1.0, 4.0),
        ("mean", 3.0),
    ],
)
def test_keeps_best_deterministic_solution(
    det_repr: float | str,
    expected_objective: float,
):
    """With max size 1, best deterministic schedule is kept."""
    simh, best = _run_sim_last(
        det_repr=det_repr,
        max_size_elite_set=1,
        frac_final_sims=0.0,
    )
    assert best is not None
    assert len(simh.elite_set) == 1
    assert best.schedule[0] == [0, 1]
    assert best.num_sims == 0
    assert best.meta_data is not None
    assert best.meta_data["objective"] == expected_objective


def test_final_phase_spends_time_in_simulation():
    """Final simulation phase should spend positive wall-clock time."""
    simh, best = _run_sim_last(max_size_elite_set=2, frac_final_sims=0.1)
    assert best is not None
    assert _final_sim_dur(simh.logger.events) >= 0.3 * 0.1
    assert all(elite.num_sims > 0 for elite in simh.elite_set)


def test_max_size_elite_set_zero():
    """With max_size_elite_set=0, no elites are kept."""
    simh, best = _run_sim_last(max_size_elite_set=0, frac_final_sims=0.2)
    assert len(simh.elite_set) == 0
    assert best is None
