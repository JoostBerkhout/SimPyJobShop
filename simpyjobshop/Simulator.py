import time

from pyjobshop import Solution
from simpyjobshop.RandomModel import RandomModel
from simpyjobshop.SimResults import SimResults


class Simulator:
    """
    Simulates a solution's performance and stores its results.

    Attributes
    ----------
    rand_model : RandomModel
        An independent RandomModel to be used for simulations.
    solution : Solution
        The solution to be evaluated.
    results : SimResults
        Container storing Result objects from simulation runs.
    """

    def __init__(self, rand_model: RandomModel, solution: Solution):
        self.rand_model = rand_model.copy()
        self.rand_model.reset_rngs()
        self.solution = solution
        self.results = SimResults()

    def simulate(
        self,
        num_sims: int,
        time_limit: float | None = None,
        num_workers: int = 1,
        display: bool = False,
    ):
        """Simulates a solution's performance and stores the results.

        Parameters
        ----------
        num_sims : int
            The number of simulation runs.
        time_limit : float, optional
            Time limit in seconds. None means no time limit (default).
        num_workers : int, optional
            Number of workers to use. Defaults to 1, which turned out to
            be faster than using more workers in preliminary
            experiments; see
            d-krupke.github.io/cpsat-primer/05_parameters.html#parallelization
            for details.
        display : bool, optional
            Whether to display the solver output. Default is False.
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
            self.results.add_result(result)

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

    # Forwarding properties to access SimResults statistics and helpers
    @property
    def num_results(self) -> int:
        """Total number of stored simulation results."""
        return self.results.num_results

    @property
    def num_optimal(self) -> int:
        """Number of optimal simulation results."""
        return self.results.num_optimal

    @property
    def num_infeasible(self) -> int:
        """Number of infeasible simulation results."""
        return self.results.num_infeasible

    @property
    def num_non_optimal(self) -> int:
        """Number of non-optimal simulation results."""
        return self.results.num_non_optimal

    @property
    def num_sims(self) -> int:
        """Number of optimal simulation results."""
        return self.results.num_optimal

    @property
    def mean(self) -> float:
        """Mean objective value over optimal results."""
        return self.results.mean

    @property
    def variance(self) -> float:
        """Variance of objective values over optimal results."""
        return self.results.variance

    @property
    def std(self) -> float:
        """Standard deviation of objective values over optimal results."""
        return self.results.std

    @property
    def min(self) -> float:
        """Minimum objective value among optimal results."""
        return self.results.min

    @property
    def max(self) -> float:
        """Maximum objective value among optimal results."""
        return self.results.max

    def quantile(self, q: float) -> float:
        """Return the q-th quantile of optimal objective values."""
        return self.results.quantile(q)

    def plot_histogram(self, *args, **kwargs):
        """Plot a histogram of optimal objective values.

        All positional and keyword arguments are forwarded to
        SimResults.plot_histogram.
        """
        return self.results.plot_histogram(*args, **kwargs)

    def summary(self) -> str:
        """Return a textual summary of the simulation results."""
        return self.results.summary()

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
