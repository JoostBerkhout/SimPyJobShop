from typing import Any

from pyjobshop import Solution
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


class SimNearOptimumConfig(BaseConfig):
    """
    Configuration for SimNearOptimum simheuristic.

    Attributes
    ----------
    det_repr : float | str
        Deterministic representation ('mean' or quantile float).
        Default ``"mean"``.
    num_sims : int
        Number of simulations per elite solution.
        Default ``25``.
    max_size_elite_set : int | None
        Maximum number of elite solutions to maintain.
        ``None`` means no limit. Default ``None``.
    frac_budget_final_elites_sim : float
        Fraction of time budget for final elite simulations.
        Default ``0.0``.
    """

    det_repr: float | str = "mean"
    num_sims: int = 25
    max_size_elite_set: int | None = None
    frac_budget_final_elites_sim: float = 0.0


class SimNearOptimum(Simheuristic):
    """Search near deterministic optimum with final elite simulations.

    Parameters
    ----------
    config : SimNearOptimumConfig
        Algorithm settings.
    """

    def __init__(self, config: SimNearOptimumConfig):
        super().__init__(config)
        self.config: SimNearOptimumConfig = config

    def run(
        self,
        random_model: RandomModel,
        run_config: RunConfig = DEFAULT_RUN_CONFIG,
        run_name: str | None = None,
        wandb_kwargs: dict[str, Any] | None = None,
    ) -> EliteSolution | None:
        """Execute SimNearOptimum and return best elite.

        Parameters
        ----------
        random_model : RandomModel
            Model to optimize and simulate.
        run_config : RunConfig, optional
            Run configuration. If not provided, uses default configuration.
        run_name : str | None
            Optional name for the run.
        wandb_kwargs : dict[str, Any] | None
            Extra args forwarded to `wandb.init`.

        Returns
        -------
        EliteSolution | None
            Best elite by mean, if any.
        """
        self._init_run(run_config, run_name, wandb_kwargs)
        self._find_elites(random_model, run_config)
        self._final_sims_elites(self._get_sim_time_left(run_config.time_limit))
        best = self.elite_set.get_best_mean_solution()
        self._finish_run()
        return best

    def _find_elites(self, random_model: RandomModel, run_config: RunConfig):
        """Find elites within deterministic optimization budget.

        Parameters
        ----------
        random_model : RandomModel
            Model to optimize deterministically.
        run_config : RunConfig
            Run settings incl. time and workers.
        """
        self.logger.log_event("Start finding elites.")
        time_det_opt = self._get_time_det_opt(run_config.time_limit)
        exclude_solutions: list[Solution] = []
        remaining_time = time_det_opt - self._time_spent_in_run
        random_model.set_data(self.config.det_repr)
        while remaining_time > 0:
            result = self._deterministic_optimization(
                model=random_model,
                time_limit=remaining_time,
                num_workers=run_config.num_workers,
                exclude_solutions=exclude_solutions,
            )

            if result.status not in SOLUTION_FOUND_STATUS:
                self.logger.log_event("Break search: no more solutions.")
                break

            solution = result.best
            self.logger.log_metric("Objective", result.objective)
            exclude_solutions.append(solution)

            # Simulate and add solution to elite set
            new_elite = self._create_and_sim_elite(
                solution=solution,
                rand_model=random_model,
                num_sims=self.config.num_sims,
                meta_data={
                    "objective": result.objective,
                    "time_spent": self._time_spent_in_run,
                },
            )
            self._add_new_elite(new_elite, self.config.max_size_elite_set)

            # Update remaining time
            remaining_time = time_det_opt - self._time_spent_in_run
        self.logger.log_event("Finished finding elites.")

    def _get_time_det_opt(self, time_limit: float) -> float:
        """Budget for deterministic optimization.

        TODO: DRY -> Standard simheuristic also uses some of these methods.

        Parameters
        ----------
        time_limit : float
            Total time budget in seconds.

        Returns
        -------
        float
            Time for deterministic optimization.
        """
        frac_det_opt = 1 - self.config.frac_budget_final_elites_sim
        return frac_det_opt * time_limit

    def _get_time_final_sims(self, time_limit: float) -> float:
        """Budget for final elite simulations.

        Parameters
        ----------
        time_limit : float
            Total time budget in seconds.

        Returns
        -------
        float
            Time for final elite simulations.
        """
        return self.config.frac_budget_final_elites_sim * time_limit

    def _get_sim_time_left(self, time_limit: float) -> float:
        """Remaining time allowed for final elite simulations.

        Parameters
        ----------
        time_limit : float
            Total time budget in seconds.

        Returns
        -------
        float
            Remaining time for final sims, clipped by elapsed time.
        """
        remaining_time = time_limit - self._time_spent_in_run
        time_final_sims = self._get_time_final_sims(time_limit)
        rem_time_final_sims = min(time_final_sims, remaining_time)
        return rem_time_final_sims
