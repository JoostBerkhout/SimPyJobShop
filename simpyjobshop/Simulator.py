import time
from typing import List

import numpy as np

from pyjobshop import Solution
from simpyjobshop.RandomModel import RandomModel


class Simulator:
    """
    Simulates a solution's performance and stores its results.

    Attributes
    ----------
    rand_model
        An independent RandomModel to be used for simulations.
    solution
        Representing the solution to be evaluated.
    results
        List of results from simulation runs.
    """

    def __init__(self, rand_model: RandomModel, solution: Solution):
        self.rand_model = rand_model.copy()
        self.rand_model.reset_rngs()
        self.solution = solution
        self.results: List[float] = []

    # TODO: Implement parallel_simulate()
    # def parallel_simulate(
    #     self,
    #     num_sims: int,
    #     num_workers: int | None = None,
    #     ) -> None:
    #     """
    #     Performs `num_sims` simulation runs in parallel using process_map.
    #
    #     Parameters
    #     ----------
    #     num_sims : int
    #         The number of simulations to run.
    #     num_workers : int, optional
    #         Number of parallel workers to use, by default None.
    #
    #     Notes
    #     -----
    #     - Results are appended to self.results in order of input.
    #     """
    #
    #     data_list = [self.data_generator.random() for _ in range(num_sims)]
    #     args_list = [
    #         (self.solution, self.problem, data, 1) for data in data_list
    #         ]
    #
    #     results = process_map(
    #         Simulator._single_sim,
    #         args_list,
    #         max_workers=num_workers,
    #         )
    #
    #     self.results.extend(results)

    def simulate(
        self,
        num_sims: int,
        time_limit: float | None = None,
        num_workers: int | None = None,
        display: bool = False,
    ):
        """
        Simulates a solution's performance and stores the results.

        Parameters
        ----------
        num_sims
            The number of simulation runs.
        time_limit
            Time limit in seconds, by default None which means no time limit.
        num_workers
            # workers used, by default None which equals all it can find.
        display
            Whether to display the solver output. Default ``False``.
        """
        start_time = time.time()
        for _ in range(num_sims):
            if Simulator.time_limit_reached(start_time, time_limit):
                break  # TODO: I do not find this very elegant
            self.rand_model.set_random_data()
            result = self.rand_model.solve(
                num_workers=num_workers,
                fix_solution=self.solution,
                display=display,
            )
            self.results.append(result.objective)

    @staticmethod
    def time_limit_reached(
        start_time: float, time_limit: float | None
    ) -> bool:
        """
        Checks if time limit has been reached since a starting time.
        All times are in seconds.

        Parameters
        ----------
        start_time
            The time (in sec) when the timing was started.
        time_limit
            The time limit (in sec). If it is None, there is no time limit.

        Returns
        -------
        bool
            True if time limit is reached since the start time, False else.
        """
        if time_limit is None:
            return False
        elapsed_time = time.time() - start_time
        remaining_time = time_limit - elapsed_time
        return remaining_time <= 0

    @property
    def num_sims(self) -> int:
        """
        Returns the number of simulation runs.

        Returns
        -------
        int
            The number of simulation runs.
        """
        return len(self.results)

    @property
    def mean(self) -> float:
        """
        Computes the mean of the simulation results.

        Returns
        -------
        float
            The mean of simulation results, or nan if no simulations were run.
        """
        return np.mean(self.results) if len(self.results) > 0 else np.nan

    @property
    def variance(self) -> float:
        """
        Computes the variance of the simulation results.

        Returns
        -------
        float
            The variance of simulation results, or nan if no sims. were run.
        """
        return np.var(self.results) if len(self.results) > 0 else np.nan
