import sys
import time
import types

import pytest

from pyjobshop import SolveStatus
from simpyjobshop.simheuristics.config import (
    DEFAULT_RUN_CONFIG,
    BaseConfig,
    RunConfig,
)
from simpyjobshop.simheuristics.Simheuristic import Simheuristic


class DummySimheuristic(Simheuristic):
    """Minimal concrete subclass for testing protected helpers."""

    def run(
        self,
        random_model,
        run_config: RunConfig = DEFAULT_RUN_CONFIG,
        run_name: str | None = None,
        wandb_kwargs: dict[str, object] | None = None,
    ):
        self._init_run(run_config, run_name)
        # No actual search; just return None to satisfy signature
        return None


def test_cannot_instantiate_abstract():
    # Guard that the base class remains abstract
    with pytest.raises(TypeError):
        Simheuristic(BaseConfig())


def test_init_run_sets_state():
    cfg = RunConfig(time_limit=1, num_workers=1, use_wandb=False)
    dummy_config = BaseConfig()
    dummy = DummySimheuristic(dummy_config)

    # Before init
    assert dummy.config == dummy_config
    assert "pre_run" in dummy.logger.run_name
    assert dummy.elite_set is not None
    assert dummy.start_time_run == 0.0

    # Initialize run
    dummy._init_run(cfg, run_name="unit_run")
    time.sleep(0.001)

    # Logger initialized and event recorded
    assert dummy.logger.run_name == "unit_run"
    assert all("New run initialization" in m for _, m in dummy.logger.events)
    assert 0.0 < dummy._time_spent_in_run < 1.0


def test_create_and_add_elite_and_final_sims(monkeypatch):
    # Dummy EliteSolution that records simulate calls
    class DummyElite:
        def __init__(self, solution, random_model, meta_data):
            self.solution = solution
            self.random_model = random_model
            self.meta_data = meta_data
            self._num_sims = 0
            self._mean = 10.0

        def simulate(self, n: int):
            self._num_sims += n

        @property
        def mean(self) -> float:
            return self._mean

        @property
        def num_sims(self) -> int:
            return self._num_sims

    # Replace EliteSolution in the Simheuristic module with our Dummy
    module_path = "simpyjobshop.simheuristics.Simheuristic"
    simheuristic_module = sys.modules[module_path]
    monkeypatch.setattr(simheuristic_module, "EliteSolution", DummyElite)

    dummy = DummySimheuristic(BaseConfig())

    # Create and simulate an elite
    sol = object()
    rand_model = object()
    elite = dummy._create_and_sim_elite(sol, rand_model, 3, {"k": 1})
    assert isinstance(elite, DummyElite)
    assert elite.num_sims == 3

    # Add elite and cap set size to 1
    dummy._add_new_elite(elite, max_size_elite_set=1)
    assert len(dummy.elite_set) == 1

    # Final sims with zero time still logs start/end
    dummy._final_sims_elites(0.0)
    events = [m for _, m in dummy.logger.events]
    assert any("Start final simulations" in m for m in events)
    assert any("Final simulations elite set completed" in m for m in events)


def test_deterministic_optimization_logs_and_returns():
    # Minimal RandomModel stub with a `solve` method matching signature
    class RM:
        def solve(
            self,
            *,
            display,
            time_limit,
            num_workers,
            initial_solution,
            exclude_solutions,
            callback,
        ):
            return types.SimpleNamespace(
                status=SolveStatus.OPTIMAL, objective=123.0
            )

    dummy = DummySimheuristic(BaseConfig())

    res = dummy._deterministic_optimization(RM(), time_limit=0.01)
    assert res.status == SolveStatus.OPTIMAL
    assert res.objective == 123.0

    events = [m for _, m in dummy.logger.events]
    assert any("Start solving model" in m for m in events)
    assert any("Solver finished with status Optimal" in m for m in events)
