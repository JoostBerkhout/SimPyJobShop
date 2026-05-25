from typing import Any

from simpyjobshop import RandomModel
from simpyjobshop.simheuristics.config import (
    DEFAULT_RUN_CONFIG,
    BaseConfig,
    RunConfig,
)
from simpyjobshop.simheuristics.EliteSolution import EliteSolution
from simpyjobshop.simheuristics.Simheuristic import Simheuristic
from simpyjobshop.simheuristics.SolutionCallback import SolutionCallback


class SimLastHeuristicConfig(BaseConfig):
    """
    Configuration for SimLastHeuristic simheuristic.

    Attributes
    ----------
    det_repr : float | str
        Deterministic representation ('mean' or quantile float).
        Default ``"mean"``.
    max_size_elite_set : int | None
        Maximum number of elite solutions to maintain.
        ``None`` means no limit. Default ``None``.
    frac_budget_final_elites_sim : float
        Fraction of time budget for final elite simulations.
        Default ``0.0``.
    """

    det_repr: float | str = "mean"
    max_size_elite_set: int | None = None
    frac_budget_final_elites_sim: float = 0.0


class SimLastHeuristic(Simheuristic):
    """Collect deterministic elites and simulate only in the final phase.

    Parameters
    ----------
    config : SimLastHeuristicConfig
        Algorithm settings.
    """

    def __init__(self, config: SimLastHeuristicConfig):
        super().__init__(config)
        self.config: SimLastHeuristicConfig = config

    def run(
        self,
        random_model: RandomModel,
        run_config: RunConfig = DEFAULT_RUN_CONFIG,
        run_name: str | None = None,
        wandb_kwargs: dict[str, Any] | None = None,
    ) -> EliteSolution | None:
        """Execute the algorithm and return best elite.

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
            Best elite by simulation mean if available, otherwise by
            deterministic objective.
        """
        self._init_run(run_config, run_name, wandb_kwargs)
        self._find_elites(random_model, run_config)
        sim_time_left = self._get_sim_time_left(run_config.time_limit)
        self._final_sims_elites(sim_time_left)
        self._finish_run()
        return self._get_best_elite()

    def _find_elites(self, random_model: RandomModel, run_config: RunConfig):
        """Find deterministic elites using a callback.

        Parameters
        ----------
        random_model : RandomModel
            Model optimized deterministically.
        run_config : RunConfig
            Run settings incl. time and workers.
        """
        self.logger.log_event("Start finding elites.")
        time_det_opt = self._get_time_det_opt(run_config.time_limit)
        remaining_time = time_det_opt - self._time_spent_in_run

        random_model.set_data(self.config.det_repr)
        callback = self._create_callback_fun(random_model, self)
        _ = self._deterministic_optimization(
            model=random_model,
            time_limit=remaining_time,
            num_workers=run_config.num_workers,
            callback=SolutionCallback(callback),
        )

    @staticmethod
    def _create_callback_fun(
        random_model: RandomModel,
        simheuristic: "SimLastHeuristic",
    ):
        """Create callback invoked when a new solution is found."""

        def callback_fun(cb: SolutionCallback):
            simheuristic.logger.log_event("Solution callback triggered.")
            assert cb.solution_convertor is not None
            solution = cb.solution_convertor(cb)
            new_solution = simheuristic.elite_set.is_new_schedule(solution)

            if new_solution:
                simheuristic.logger.log_metric("Objective", cb.objective_value)
                new_elite = EliteSolution(
                    solution,
                    random_model,
                    meta_data={
                        "objective": cb.objective_value,
                        "time_spent": simheuristic._time_spent_in_run,
                    },
                )
                simheuristic._add_new_elite(new_elite)
                simheuristic._trim_elites_by_det_objective()
            else:
                simheuristic.logger.log_event(
                    "Solution callback: solution already in elite set."
                )

        return callback_fun

    def _trim_elites_by_det_objective(self):
        """Keep only the top-n elites by deterministic objective."""
        max_size = self.config.max_size_elite_set
        if max_size is None:
            return

        elites = sorted(self.elite_set, key=self._det_objective)
        self.elite_set._solutions = elites[:max_size]  # type: ignore

    @staticmethod
    def _det_objective(elite: EliteSolution) -> float:
        """Deterministic objective stored in elite metadata."""
        assert elite.meta_data is not None
        return float(elite.meta_data["objective"])

    def _get_best_elite(self) -> EliteSolution | None:
        """Return best elite after final simulations."""
        if len(self.elite_set) == 0:
            return None
        if self.elite_set.all_simulated():
            return self.elite_set.get_best_mean_solution()
        return min(self.elite_set, key=self._det_objective)

    def _get_time_det_opt(self, time_limit: float) -> float:
        """Budget for deterministic optimization."""
        frac_det_opt = 1 - self.config.frac_budget_final_elites_sim
        return frac_det_opt * time_limit

    def _get_time_final_sims(self, time_limit: float) -> float:
        """Budget for final elite simulations."""
        return self.config.frac_budget_final_elites_sim * time_limit

    def _get_sim_time_left(self, time_limit: float) -> float:
        """Remaining time allowed for final elite simulations."""
        remaining_time = time_limit - self._time_spent_in_run
        time_final_sims = self._get_time_final_sims(time_limit)
        rem_time_final_sims = min(time_final_sims, remaining_time)
        return rem_time_final_sims
