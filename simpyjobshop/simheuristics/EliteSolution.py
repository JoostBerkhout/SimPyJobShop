from typing import Any, Dict, Optional

from pyjobshop import Solution
from simpyjobshop.RandomModel import RandomModel
from simpyjobshop.Simulator import Simulator
from simpyjobshop.solvers.ortools import SimCPModel


class EliteSolution:
    """
    Container for a promising deterministic solution.

    An ``EliteSolution`` couples a deterministic
    :class:`pyjobshop.Solution` with the
    :class:`simpyjobshop.Simulator` that evaluates it, using a shared
    :class:`simpyjobshop.RandomModel`.

    The class keeps simulation-related state and optional metadata close
    to the underlying solution without modifying the PyJobShop library.

    Parameters
    ----------
    solution : Solution
        Deterministic solution that is considered promising.
    random_model : RandomModel
        Stochastic model used to construct the internal ``Simulator``.
    meta_data : dict[str, Any]
        Optional meta information such as time found, iteration index,
        bounds, or heuristic name.

    Attributes
    ----------
    solution : Solution
        Wrapped deterministic solution.
    simulator : Simulator
        Simulator used to evaluate ``solution`` under uncertainty.
    meta_data : dict[str, Any]
        User-defined metadata associated with the solution. For
        example, the time when solution was found, or the objective
        value of a deterministic evaluation.
    """

    def __init__(
        self,
        solution: Solution,
        random_model: RandomModel,
        meta_data: Optional[Dict[str, Any]] = None,
    ):
        self.solution = solution
        self.simulator = Simulator(random_model, solution)
        self.meta_data = meta_data

    def __repr__(self) -> str:
        """
        Return string representation of the elite solution.

        Returns
        -------
        str
            String showing number of simulations, mean, and variance.
        """
        if self.num_sims == 0:
            return "EliteSolution(num_sims=0, not yet simulated)"
        return (
            f"EliteSolution(num_sims={self.num_sims}, "
            f"mean={self.mean:.2f}, variance={self.variance:.2f})"
        )

    def simulate(self, num_sims: int) -> None:
        """
        Run additional simulations for this elite solution.

        This is a convenience wrapper around
        :meth:`Simulator.simulate`.

        Parameters
        ----------
        num_sims : int
            Number of additional simulations to perform.
        """
        self.simulator.simulate(num_sims)

    @property
    def schedule(self) -> Dict[int, list[int]]:
        """
        Schedule represented by this elite solution.

        Convenience access to :attr:`Solution.schedule`.

        Returns
        -------
        Dict[int, list[int]]
            Maps resource indices to scheduled task indices.
        """
        return SimCPModel.find_schedule_per_resource(self.solution)

    @property
    def mean(self) -> float:
        """
        Sample mean of the simulated objective values.

        Convenience access to :attr:`Simulator.mean`.

        Returns
        -------
        float
            Mean objective value over all completed simulations.
        """
        return self.simulator.mean

    @property
    def variance(self) -> float:
        """
        Sample variance of the simulated objective values.

        Convenience access to :attr:`Simulator.variance`.

        Returns
        -------
        float
            Variance of the objective values over all simulations.
        """
        return self.simulator.variance

    @property
    def num_sims(self) -> int:
        """Number of completed simulations for this elite solution.

        Convenience access to :attr:`Simulator.num_sims`.

        Returns
        -------
        int
            Number of simulations that have been run.
        """
        return self.simulator.num_sims
