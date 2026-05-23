from types import SimpleNamespace

import pytest

from simpyjobshop.simheuristics.config import RunConfig
from simpyjobshop.simheuristics.DynamicSimheuristic import (
    DynamicSimheuristic,
    DynamicSimheuristicConfig,
)
from tests.example_problems import one_random_machine_one_job

_RUN_CFG = RunConfig(time_limit=0.3, num_workers=1, use_wandb=False)


def _run_dynamic_simheuristic(
    det_reprs: list[str | float] | None = None,
    num_sims: int = 5,
    max_size_elite_set: int | None = 10,
    frac_final_sims: float = 0.0,
):
    rand_model = one_random_machine_one_job()
    cfg = DynamicSimheuristicConfig(
        num_sims=num_sims,
        max_size_elite_set=max_size_elite_set,
        score_finding_new_elite=1,
        score_finding_new_best=2,
        init_score=1,
        max_time_per_cp_solve=0.25,
        det_reprs=["mean"] if det_reprs is None else det_reprs,
        frac_budget_final_elites_sim=frac_final_sims,
    )
    simh = DynamicSimheuristic(cfg)
    best = simh.run(rand_model, _RUN_CFG, run_name="test_dynamic_simh")
    return simh, best


def _final_sim_dur(events: list[tuple[float, str]]) -> float:
    """Return duration between final simulation start and end logs."""
    start_final_sims = None
    end_final_sims = None
    for time, msg in events:
        if msg == "Start final simulations of elite set.":
            start_final_sims = time
        elif msg == "Final simulations elite set completed.":
            end_final_sims = time
    assert start_final_sims is not None and end_final_sims is not None
    return end_final_sims - start_final_sims


def test_dynamic_run_core_behavior(monkeypatch):
    """Use all det_reprs, find one elite, and spend no final sim time."""
    det_reprs = ["mean", 0.0, 1.0]
    cycle = iter(det_reprs)
    original = DynamicSimheuristic._select_weighted_random_key

    def _choose(scores):
        try:
            return next(cycle)
        except StopIteration:
            return original(scores)

    monkeypatch.setattr(
        DynamicSimheuristic,
        "_select_weighted_random_key",
        staticmethod(_choose),
    )

    simh, best = _run_dynamic_simheuristic(
        det_reprs=det_reprs,
        num_sims=7,
        frac_final_sims=0.0,
    )

    msgs = [m for _, m in simh.logger.events]
    det_reprs_used = {
        m.split("Starting solve on ", 1)[1].split(" with scores", 1)[0]
        for m in msgs
        if m.startswith("Starting solve on ")
    }

    assert det_reprs_used.issuperset({"mean", "0.0", "1.0"})
    assert len(simh.elite_set) == 1
    assert best is not None
    assert best.schedule[0] == [0]
    assert simh.elite_set[0].simulator.results.num_optimal == 7
    assert _final_sim_dur(simh.logger.events) == pytest.approx(0.0, abs=1e-3)


def test_max_size_elite_set_zero():
    """With max_size_elite_set=0, elite set remains empty."""
    simh, best = _run_dynamic_simheuristic(max_size_elite_set=0)
    assert len(simh.elite_set) == 0
    assert best is None


def test_final_sims_time_invested():
    """Quick check that final simulation phase spends some time."""
    frac_final_sims = 0.1
    simh, _ = _run_dynamic_simheuristic(frac_final_sims=frac_final_sims)
    assert _final_sim_dur(simh.logger.events) > 0


def test_no_model_repr_raises():
    """At least one deterministic representation must be configured."""
    cfg = DynamicSimheuristicConfig(det_reprs=[])
    simh = DynamicSimheuristic(cfg)

    with pytest.raises(ValueError):
        _ = simh.run(
            one_random_machine_one_job(),
            _RUN_CFG,
            run_name="test_invalid",
        )


def test_select_weighted_random_key_returns_known_key():
    """Selected key is always one of the provided score keys."""
    scores = {"mean": 2, 0.5: 1}
    picked = DynamicSimheuristic._select_weighted_random_key(scores)
    assert picked in scores


def test_select_weighted_random_key_invalid_scores_raise():
    """Selection should fail for negative or all-zero score weights."""
    with pytest.raises(ValueError, match="non-negative"):
        _ = DynamicSimheuristic._select_weighted_random_key({"mean": -1})

    with pytest.raises(ValueError, match="not all scores are zero"):
        _ = DynamicSimheuristic._select_weighted_random_key({"mean": 0})


def test_update_scores_new_best_improves_model_score():
    """Finding a new best elite should increase selected model score."""
    cfg = DynamicSimheuristicConfig(
        score_finding_new_best=5,
        score_finding_new_elite=3,
    )
    simh = DynamicSimheuristic(cfg)
    simh.elite_set.get_best_mean_solution = lambda: SimpleNamespace(mean=7.0)
    simh.elite_set.get_worst_mean_solution = lambda: SimpleNamespace(mean=10.0)

    scores = {"mean": 2}
    tracker = {"best_mean": 10.0, "worst_mean": 10.0}

    simh._update_scores(scores, "mean", tracker)

    assert scores["mean"] == 7
    assert tracker == {"best_mean": 7.0, "worst_mean": 10.0}


def test_update_scores_new_elite_improves_model_score():
    """Finding a new non-best elite should increase selected model score."""
    cfg = DynamicSimheuristicConfig(
        score_finding_new_best=5,
        score_finding_new_elite=3,
    )
    simh = DynamicSimheuristic(cfg)
    simh.elite_set.get_best_mean_solution = lambda: SimpleNamespace(mean=7.0)
    simh.elite_set.get_worst_mean_solution = lambda: SimpleNamespace(mean=9.0)

    scores = {"mean": 2}
    tracker = {"best_mean": 7.0, "worst_mean": 10.0}

    simh._update_scores(scores, "mean", tracker)

    assert scores["mean"] == 5
    assert tracker == {"best_mean": 7.0, "worst_mean": 9.0}


def test_update_scores_no_improvement():
    """Finding no new elite should decrease selected model score."""
    cfg = DynamicSimheuristicConfig(
        score_finding_new_best=5,
        score_finding_new_elite=3,
    )
    simh = DynamicSimheuristic(cfg)
    simh.elite_set.get_best_mean_solution = lambda: SimpleNamespace(mean=7.0)
    simh.elite_set.get_worst_mean_solution = lambda: SimpleNamespace(mean=9.0)

    scores = {"mean": 2, 0.6: 3}
    tracker = {"best_mean": 7.0, "worst_mean": 9.0}

    simh._update_scores(scores, "mean", tracker)

    assert scores == {"mean": 1, 0.6: 3}
    assert tracker == {"best_mean": 7.0, "worst_mean": 9.0}

    # Another update should keep score to 1
    simh._update_scores(scores, "mean", tracker)
    assert scores == {"mean": 1, 0.6: 3}


def test_update_scores_without_elites_keeps_scores():
    """If no elites exist yet, scores and tracker are unchanged."""
    cfg = DynamicSimheuristicConfig()
    simh = DynamicSimheuristic(cfg)
    simh.elite_set.get_best_mean_solution = lambda: None
    simh.elite_set.get_worst_mean_solution = lambda: None

    scores = {"mean": 4}
    tracker = {"best_mean": 10.0, "worst_mean": 12.0}

    simh._update_scores(scores, "mean", tracker)

    assert scores == {"mean": 4}
    assert tracker == {"best_mean": 10.0, "worst_mean": 12.0}
