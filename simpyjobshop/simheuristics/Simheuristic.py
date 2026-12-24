import time
from abc import ABC, abstractmethod
from typing import Any

from pyjobshop import Result, Solution, SolveStatus
from simpyjobshop import RandomModel
from simpyjobshop.SAAModel import SAAModel
from simpyjobshop.simheuristics.config import (
    DEFAULT_RUN_CONFIG,
    BaseConfig,
    RunConfig,
)
from simpyjobshop.simheuristics.EliteSet import EliteSet
from simpyjobshop.simheuristics.EliteSolution import EliteSolution
from simpyjobshop.simheuristics.Logger import Logger
from simpyjobshop.solvers.ortools.SolutionCallback import SolutionCallback

SOLUTION_FOUND_STATUS = {SolveStatus.OPTIMAL, SolveStatus.FEASIBLE}


class Simheuristic(ABC):
    """Base class for simheuristics.

    Parameters
    ----------
    config : BaseConfig
        Global config for this simheuristic.
    """

    def __init__(self, config: BaseConfig):
        self.config = config
        self.logger: Logger = Logger(use_wandb=False, run_name="pre_run")
        self.elite_set: EliteSet = EliteSet()
        self.start_time_run: float = 0.0  # Helper to track time spent in run

    @abstractmethod
    def run(
        self,
        random_model: RandomModel,
        run_config: RunConfig = DEFAULT_RUN_CONFIG,
        run_name: str | None = None,
        wandb_kwargs: dict[str, Any] | None = None,
    ) -> EliteSolution | None:
        """Execute a simheuristic run.

        Parameters
        ----------
        random_model : RandomModel
            Model to optimize and simulate.
        run_config : RunConfig, optional
            Runtime settings. If not provided, uses default configuration.
        run_name : str | None
            Optional explicit run name.
        wandb_kwargs : dict[str, Any] | None
            Extra args forwarded to `wandb.init`.

        Returns
        -------
        EliteSolution | None
            Best elite, if any.
        """
        pass

    @property
    def _time_spent_in_run(self):
        """Seconds elapsed since `_init_run` was called.

        Returns
        -------
        float
            Elapsed time in seconds.
        """
        return time.time() - self.start_time_run

    def _init_run(
        self,
        run_config: RunConfig,
        run_name: str | None = None,
        wandb_kwargs: dict[str, Any] | None = None,
    ):
        """Init logger, timers, and elite set for a new run.

        Parameters
        ----------
        run_config : RunConfig
            Run settings (e.g., time limit, wandb usage).
        run_name : str | None
            Optional name for the run.
        wandb_kwargs : dict[str, Any] | None
            Extra args passed to `wandb.init`.
        """
        self.logger = Logger(
            use_wandb=run_config.use_wandb,
            run_name=run_name,
            wandb_kwargs=wandb_kwargs,
        )
        self.logger.log_event("New run initialization.")
        self.start_time_run = time.time()  # Start time of run after wandb init
        self.elite_set = EliteSet()

    def _deterministic_optimization(
        self,
        model: RandomModel | SAAModel,
        time_limit: float,
        display: bool = False,
        num_workers: int | None = None,
        initial_solution: Solution | None = None,
        exclude_solutions: list[Solution] | None = None,
        callback: SolutionCallback | None = None,
    ) -> Result:
        """Solve the model deterministically.

        Parameters
        ----------
        model : RandomModel | SAAModel
            Model to solve.
        time_limit : float
            Time limit in seconds.
        display : bool
            Whether to display the solver output. Default ``False``.
        num_workers : int | None
            Optional number of workers.
        initial_solution : Solution | None
            Optional warm start.
        exclude_solutions : list[Solution] | None
            Solutions to exclude.
        callback : SolutionCallback | None
            Optional solver callback.

        Returns
        -------
        Result
            Solver result.
        """
        self.logger.log_event("Start solving model.")
        result = model.solve(
            time_limit=time_limit,
            display=display,
            num_workers=num_workers,
            initial_solution=initial_solution,
            exclude_solutions=exclude_solutions,
            callback=callback,
        )
        self.logger.log_event(
            f"Solver finished with status {result.status.value}"
            f" and objective {result.objective}."
        )
        return result

    def _add_new_elite(
        self, elite: EliteSolution, max_size_elite_set: int | None = None
    ):
        """Add an elite and cap elite set size.

        Parameters
        ----------
        elite : EliteSolution
            Elite to add.
        max_size_elite_set : int | None, optional
            Keep only top-n elites if given. Default is ``None`` (no limit).
        """
        self.logger.log_event(f"Adding elite with mean: {elite.mean}.")
        self.elite_set.add(elite)
        if max_size_elite_set is not None:
            self.elite_set.keep_top_n(max_size_elite_set)
        self.logger.log_event(f"Size elite set is now {len(self.elite_set)}.")

    def _create_and_sim_elite(
        self,
        solution: Solution,
        rand_model: RandomModel,
        num_sims: int,
        meta_data: dict,
    ) -> EliteSolution:
        """Build an elite from a solution and simulate it.

        Parameters
        ----------
        solution : Solution
            Base solution.
        rand_model : RandomModel
            Random model used to simulate.
        num_sims : int
            Number of replications.
        meta_data : dict
            Extra info stored with the elite.

        Returns
        -------
        EliteSolution
            The new, simulated elite.
        """
        self.logger.log_event("Creating and simulating new elite solution.")
        new_elite = EliteSolution(solution, rand_model, meta_data)
        new_elite.simulate(num_sims)
        self.logger.log_event(
            f"New elite has mean: {new_elite.mean}"
            f" based on {new_elite.num_sims} sims."
        )
        return new_elite

    def _final_sims_elites(self, time_limit: float):
        """Simulate elites until the time limit.

        Parameters
        ----------
        time_limit : float
            Remaining time budget in seconds.
        """
        self.logger.log_event("Start final simulations of elite set.")
        self.elite_set.simulate_to_time_limit(time_limit)
        self.logger.log_event("Final simulations elite set completed.")

    def _finish_run(self):
        """Finish current run."""
        self.logger.finish_wandb()
