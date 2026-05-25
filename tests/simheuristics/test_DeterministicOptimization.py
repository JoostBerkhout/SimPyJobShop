import pytest

from simpyjobshop.simheuristics.config import RunConfig
from simpyjobshop.simheuristics.DeterministicOptimization import (
    DeterministicOptimization,
    DeterministicOptimizationConfig,
)
from tests.example_problems import one_random_machine

_RUN_CFG = RunConfig(time_limit=0.3, num_workers=1, use_wandb=False)


@pytest.mark.parametrize(
    "det_repr, expected_obj",
    [
        (0.0, 2.0),
        (0.5, 3.0),
        (1.0, 4.0),
        ("mean", 3.0),
    ],
)
def test_run_returns_expected_solution_for_det_repr(
    det_repr: float | str,
    expected_obj: float,
):
    """Run should return one unsimulated elite with correct objective."""
    rand_model = one_random_machine()
    cfg = DeterministicOptimizationConfig(det_repr=det_repr)
    simh = DeterministicOptimization(cfg)

    elite = simh.run(rand_model, _RUN_CFG, run_name="test_det_opt")

    assert elite is not None
    assert elite.schedule[0] == [0, 1]
    assert elite.num_sims == 0
    assert elite.meta_data is not None
    assert elite.meta_data["objective"] == expected_obj
