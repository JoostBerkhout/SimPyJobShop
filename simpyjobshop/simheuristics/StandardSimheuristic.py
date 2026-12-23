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


class StandardSimheuristicConfig(BaseConfig):
    """
    Configuration for StandardSimheuristic simheuristic.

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


class StandardSimheuristic(Simheuristic):
    """Standard simheuristic with callback-based elite discovery.

    Parameters
    ----------
    config : StandardSimheuristicConfig
        Algorithm settings.
    """

    def __init__(self, config: StandardSimheuristicConfig):
        super().__init__(config)
        self.config: StandardSimheuristicConfig = config

    def run(
        self,
        random_model: RandomModel,
        run_config: RunConfig = DEFAULT_RUN_CONFIG,
        run_name: str | None = None,
        wandb_kwargs: dict[str, Any] | None = None,
    ) -> EliteSolution | None:
        """Execute the algorithm and return best elite by mean.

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
        self._finish_run()
        return self.elite_set.get_best_mean_solution()

    def _find_elites(self, random_model: RandomModel, run_config: RunConfig):
        """Find elites using deterministic opt with a callback.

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
        random_model: RandomModel, simheuristic: "StandardSimheuristic"
    ):
        """Create callback invoked when a new solution is found.

        Parameters
        ----------
        random_model : RandomModel
            Model providing stochastic evaluation.
        simheuristic : StandardSimheuristic
            Instance managing logging and elite set.

        Returns
        -------
        callable
            Function receiving `SolutionCallback` and updating elite set.

        TODO: Storing `random_model` in the simheuristic could simplify this.
            But it does lead to a closer connection between the simheuristic
            and the model, which may not be ideal for modularity.
        """

        def callback_fun(cb: SolutionCallback):
            simheuristic.logger.log_event("Solution callback triggered.")
            assert cb.solution_convertor is not None
            solution = cb.solution_convertor(cb)
            new_solution = simheuristic.elite_set.is_new_schedule(solution)

            if new_solution:
                simheuristic.logger.log_metric("Objective", cb.objective_value)
                new_elite = simheuristic._create_and_sim_elite(
                    solution=solution,
                    rand_model=random_model,
                    num_sims=simheuristic.config.num_sims,
                    meta_data={
                        "objective": cb.objective_value,
                        "time_spent": simheuristic._time_spent_in_run,
                    },
                )
                simheuristic._add_new_elite(
                    new_elite, simheuristic.config.max_size_elite_set
                )
            else:
                simheuristic.logger.log_event(
                    "Solution callback: solution already in elite set."
                )

        return callback_fun

    def _get_time_det_opt(self, time_limit: float) -> float:
        """Budget for deterministic optimization.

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
