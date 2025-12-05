from typing import Any

from pyjobshop import Solution
from simpyjobshop import RandomModel
from simpyjobshop.SAAModel import SAAModel
from simpyjobshop.simheuristics.config import BaseConfig, RunConfig
from simpyjobshop.simheuristics.EliteSolution import EliteSolution
from simpyjobshop.simheuristics.Simheuristic import Simheuristic


class SAAConfig(BaseConfig):
    """
    Configuration for SAA algorithm.

    Parameters
    ----------
    num_scenarios : int
        Number of scenarios to sample for the SAA model. Also used
        as the initial number of simulations for the elite solution.
    """

    num_scenarios: int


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

    def run(
        self,
        random_model: RandomModel,
        run_config: RunConfig,
        run_name: str | None = None,
        wandb_kwargs: dict[str, Any] | None = None,
    ) -> EliteSolution | None:
        """
        Execute SAA and return the best solution.

        Parameters
        ----------
        random_model : RandomModel
            Random model to optimize and simulate.
        run_config : RunConfig
            Runtime configuration.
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

        # Build SAA model with sampled scenarios
        saa_model = SAAModel()
        saa_model.add_scenario_samples(
            random_model, N=self.config.num_scenarios
        )

        # Solve SAA model
        result = saa_model.solve(display=False)
        self.logger.log_metric("Objective", result.objective)
        saa_solution = result.best

        # Create elite solution from SAA result
        # (only pick 1st scenario solution from SAA solution)
        num_tasks = len(random_model.tasks)
        solution = Solution(saa_solution.tasks[:num_tasks])
        elite = self._create_and_sim_elite(
            solution=solution,
            rand_model=random_model,
            num_sims=self.config.num_scenarios,
            meta_data={
                "objective": result.objective,
                "time_spent": self._time_spent_in_run,
            },
        )

        self._finish_run()
        return elite
