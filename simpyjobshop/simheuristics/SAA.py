from typing import Any

from pyjobshop import Result, Solution
from simpyjobshop import RandomModel
from simpyjobshop.SAAModel import SAAModel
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
from simpyjobshop.simheuristics.SolutionCallback import SolutionCallback


class SAAConfig(BaseConfig):
    """
    Configuration for SAA algorithm.

    Attributes
    ----------
    num_scenarios : int
        Number of scenarios to sample for the SAA model. Also used
        as the initial number of simulations for the elite solution.
    """

    num_scenarios: int
    track_found_solutions: bool = False  # TODO: Obergurgl feature


class SAA(Simheuristic):
    """
    Sample Average Approximation (SAA) algorithm.

    SAA solves a deterministic model built from multiple sampled
    scenarios. The solution is then simulated to obtain a robust
    performance estimate.

    Parameters
    ----------
    config : SAAConfig
        Algorithm configuration.
    """

    def __init__(self, config: SAAConfig):
        super().__init__(config)
        self.config: SAAConfig = config

    def run(
        self,
        random_model: RandomModel,
        run_config: RunConfig = DEFAULT_RUN_CONFIG,
        run_name: str | None = None,
        wandb_kwargs: dict[str, Any] | None = None,
    ) -> EliteSolution | None:
        """
        Execute SAA and return the best solution.

        Parameters
        ----------
        random_model : RandomModel
            Random model to optimize and simulate.
        run_config : RunConfig, optional
            Run configuration. If not provided, uses default configuration.
        run_name : str | None
            Optional name for the run.
        wandb_kwargs : dict[str, Any] | None
            Extra args forwarded to `wandb.init`.

        Returns
        -------
        EliteSolution | None
            Best elite solution if found, else None.
        """
        self._init_run(run_config, run_name, wandb_kwargs)
        saa_model = self._build_saa_model(random_model)
        result = self._solve_saa_model(saa_model, random_model, run_config)

        if result is None:
            return None

        solution = self._extract_solution_from_saa(result.best, random_model)
        elite = self._create_and_sim_elite(
            solution=solution,
            rand_model=random_model,
            num_sims=self.config.num_scenarios,
            meta_data={},
        )
        return elite

    def _build_saa_model(self, random_model: RandomModel) -> SAAModel:
        """Build SAA model with sampled scenarios.

        Parameters
        ----------
        random_model : RandomModel
            Random model to sample scenarios from.

        Returns
        -------
        SAAModel
            SAA model with sampled scenarios.
        """
        saa_model = SAAModel()
        num_scenarios = self.config.num_scenarios
        saa_model.add_scenario_samples(random_model, N=num_scenarios)
        self.logger.log_event(f"SAA Model build w. {num_scenarios} scenarios.")
        return saa_model

    def _solve_saa_model(
        self,
        saa_model: SAAModel,
        random_model: RandomModel,
        run_config: RunConfig,
    ) -> Result | None:
        """Solve the SAA model.

        TODO: rand_model is only needed for callback sims for some testing.
            Perhaps only log objectives?

        Parameters
        ----------
        saa_model : SAAModel
            SAA model to solve.
        random_model : RandomModel
            Original random model.
        run_config : RunConfig
            Run configuration.

        Returns
        -------
        Result | None
            Solver result if solution found, else None.
        """
        remaining_time = run_config.time_limit - self._time_spent_in_run
        if self.config.track_found_solutions:
            callback = SolutionCallback(
                self._create_callback_fun(random_model, self)
            )
        else:
            callback = None
        result = self._deterministic_optimization(
            model=saa_model,
            time_limit=remaining_time,
            num_workers=run_config.num_workers,
            callback=callback,
        )
        if result.status not in SOLUTION_FOUND_STATUS:
            self.logger.log_event("No solution found.")
            return None
        return result

    @staticmethod
    def _create_callback_fun(random_model: RandomModel, simheuristic: "SAA"):
        """Create callback invoked when a new solution is found.

        Parameters
        ----------
        random_model : RandomModel
            Model providing stochastic evaluation.
        simheuristic : SAA
            Instance managing logging and elite set.

        Returns
        -------
        callable
            Function receiving `SolutionCallback` and updating elite set.

        TODO: Added for testing.
        TODO: Also almost completely present in StandardSimheuristic.
        """

        def callback_fun(cb: SolutionCallback):
            simheuristic.logger.log_event("Solution callback triggered.")
            assert cb.solution_convertor is not None
            saa_solution = cb.solution_convertor(cb)

            solution = SAA._extract_solution_from_saa(
                saa_solution, random_model
            )
            new_solution = simheuristic.elite_set.is_new_schedule(solution)

            if new_solution:
                new_elite = simheuristic._create_and_sim_elite(
                    solution=solution,
                    rand_model=random_model,
                    num_sims=simheuristic.config.num_scenarios,
                    meta_data={
                        "objective": cb.objective_value,
                        "time_spent": simheuristic._time_spent_in_run,
                    },
                )
                simheuristic._add_new_elite(new_elite)
            else:
                simheuristic.logger.log_event(
                    "Solution callback: solution already in elite set."
                )

        return callback_fun

    @staticmethod
    def _extract_solution_from_saa(
        saa_solution: Solution, random_model: RandomModel
    ) -> Solution:
        """Extract first scenario solution from SAA solution.

        Parameters
        ----------
        saa_solution : Solution
            Solution from the SAA model.
        random_model : RandomModel
            Original random model.

        Returns
        -------
        Solution
            Solution for the random model (first scenario only).
        """
        num_tasks = len(random_model.tasks)
        return Solution(saa_solution.tasks[:num_tasks])
