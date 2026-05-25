from typing import Any

from simpyjobshop import RandomModel
from simpyjobshop.simheuristics.config import (
    DEFAULT_RUN_CONFIG,
    BaseConfig,
    RunConfig,
)
from simpyjobshop.simheuristics.EliteSolution import EliteSolution
from simpyjobshop.simheuristics.Simheuristic import (
    SOLUTION_FOUND_STATUS,
    Simheuristic,
)


class DeterministicOptimizationConfig(BaseConfig):
    """
    Configuration for DeterministicOptimization simheuristic.

    Attributes
    ----------
    det_repr : float | str
        Deterministic representation ('mean' or quantile float).
        Default ``"mean"``.
    """

    det_repr: float | str = "mean"


class DeterministicOptimization(Simheuristic):
    """Single deterministic solve that returns one unsimulated elite.

    Parameters
    ----------
    config : DeterministicOptimizationConfig
        Algorithm settings.
    """

    def __init__(self, config: DeterministicOptimizationConfig):
        super().__init__(config)
        self.config: DeterministicOptimizationConfig = config

    def run(
        self,
        random_model: RandomModel,
        run_config: RunConfig = DEFAULT_RUN_CONFIG,
        run_name: str | None = None,
        wandb_kwargs: dict[str, Any] | None = None,
    ) -> EliteSolution | None:
        """Run one deterministic solve and return one unsimulated elite.

        Parameters
        ----------
        random_model : RandomModel
            Model to optimize.
        run_config : RunConfig, optional
            Run configuration. If not provided, uses default configuration.
        run_name : str | None
            Optional name for the run.
        wandb_kwargs : dict[str, Any] | None
            Extra args forwarded to `wandb.init`.

        Returns
        -------
        EliteSolution | None
            Unsimulated elite from the deterministic solve, if found.
        """
        self._init_run(run_config, run_name, wandb_kwargs)
        random_model.set_data(self.config.det_repr)
        remaining_time = run_config.time_limit - self._time_spent_in_run

        result = self._deterministic_optimization(
            model=random_model,
            time_limit=remaining_time,
            num_workers=run_config.num_workers,
        )

        solution_found = result.status in SOLUTION_FOUND_STATUS
        if solution_found:
            elite = EliteSolution(
                result.best,
                random_model,
                meta_data={
                    "objective": result.objective,
                    "time_spent": self._time_spent_in_run,
                },
            )
        else:
            elite = None

        self._finish_run()
        return elite
