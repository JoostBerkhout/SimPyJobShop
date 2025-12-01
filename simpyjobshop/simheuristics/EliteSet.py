import time
from typing import Iterator, List

from pyjobshop import Solution
from simpyjobshop.simheuristics.EliteSolution import EliteSolution
from simpyjobshop.solvers.ortools import SimCPModel


class EliteSet:
    """Manages a set of elite solutions.

    Notes
    -----
    - Solutions are not required to be unique.
    - Insertion order may change (e.g., after :meth:`keep_top_n`).

    Attributes
    ----------
    _solutions : List[simpyjobshop.simheuristics.EliteSolution.EliteSolution]
        A list of elite solutions.
    """

    def __init__(self) -> None:
        self._solutions: List[EliteSolution] = []

    def __iter__(self) -> Iterator[EliteSolution]:
        return iter(self._solutions)

    def __len__(self) -> int:
        return len(self._solutions)

    def __getitem__(self, idx: int) -> EliteSolution:
        return self._solutions[idx]

    def add(self, elite_solution: EliteSolution):
        """
        Adds a new elite solution.

        Parameters
        ----------
        elite_solution : EliteSolution
            The elite solution to add.
        """
        self._solutions.append(elite_solution)

    def is_new_schedule(self, solution: Solution) -> bool:
        """
        Checks if the schedule of the given solution is new.

        Parameters
        ----------
        solution : Solution
            The solution to check.

        Returns
        -------
        bool
            True if the schedule is not already in the elite set.
        """
        schedule = SimCPModel.find_schedule_per_resource(solution)
        return all(sol.schedule != schedule for sol in self)

    def remove_worst_mean_solution(self):
        """
        Remove the elite solution with the largest mean objective.

        If the set is empty, this method does nothing.
        """
        if not self._solutions:
            return
        worst = max(self._solutions, key=lambda sol: sol.mean)
        self._solutions.remove(worst)

    def keep_top_n(self, n: int) -> None:
        """Keep only the top-``n`` elite solutions by mean objective.

        Solutions are ranked in ascending order of
        :attr:`EliteSolution.mean`. If the number of stored elite
        solutions is less than or equal to ``n``, the set is left
        unchanged. When there are exactly ``n + 1`` solutions, this
        method removes only the worst one via
        :meth:`remove_worst_mean_solution`.

        Parameters
        ----------
        n : int
            Maximum number of solutions to retain.
        """
        if len(self) <= n:
            return

        if len(self) == n + 1:
            self.remove_worst_mean_solution()
            return

        self._solutions.sort(key=lambda sol: sol.mean)
        self._solutions = self._solutions[:n]

    def get_best_mean_solution(self) -> EliteSolution | None:
        """
        Returns best solution based on mean objective value.

        If the elite set is empty, returns ``None``.
        Only works if all elite solutions have been simulated.

        Returns
        -------
        EliteSolution | None
            The best-performing elite solution, or ``None`` if empty.
        """
        if not self._solutions:
            return None
        assert self.all_simulated()
        return min(self._solutions, key=lambda sol: sol.mean)

    def get_worst_mean_solution(self) -> EliteSolution | None:
        """
        Returns worst solution based on mean objective value.

        If the elite set is empty, returns ``None``.
        Only works if all elite solutions have been simulated.

        Returns
        -------
        EliteSolution | None
            The worst-performing elite solution, or ``None`` if empty.
        """
        if not self._solutions:
            return None
        assert self.all_simulated()
        return max(self._solutions, key=lambda sol: sol.mean)

    def _summary_str(self) -> str:
        """Return a human-readable summary of the elite set."""
        if not self._solutions:
            return "Elite Set: (empty)"
        lines = ["Elite Set:"]
        for sol in self:
            sim = sol.simulator
            lines.append(
                f"Solution id: {id(sol.solution)} | "
                f"Num sims: {sim.num_sims} | "
                f"Mean: {sim.mean:.2f} | "
                f"Var: {sim.variance:.2f} | "
                f"Meta: {sol.meta_data}"
            )
        return "\n".join(lines)

    def __str__(self) -> str:  # pragma: no cover - trivial delegation
        """Return a multi-line summary of the elite set."""
        return self._summary_str()

    def all_simulated(self) -> bool:
        """Returns True if all solutions are simulated."""
        return all(sol.num_sims > 0 for sol in self)

    def simulate_to_num_sims(self, num_sims: int):
        """
        Ensures all solutions are simulated up to the given number.

        Parameters
        ----------
        num_sims : int
            Target number of simulations per solution.
        """
        for sol in self:
            extra_sims = num_sims - sol.num_sims
            if extra_sims > 0:
                sol.simulate(extra_sims)

    def simulate_to_time_limit(self, time_limit: float):
        """Simulate elites in rounds until a time limit is approximately hit.

        The method increases the common simulation target by one in each
        round and calls :meth:`simulate_to_num_sims` so that all elites
        catch up to this target. The wall-clock time is checked only
        between rounds, so the actual runtime may exceed ``time_limit``.

        Parameters
        ----------
        time_limit : float
            Approximate time allowed for simulation (in seconds).
        """
        if not self._solutions:
            return  # Empty set: nothing to simulate
        start_time = time.time()
        max_num_sims = max(sol.num_sims for sol in self) + 1
        time_spent = time.time() - start_time

        while time_spent < time_limit:
            self.simulate_to_num_sims(max_num_sims)
            max_num_sims += 1
            time_spent = time.time() - start_time

    # TODO: Parallel simulation?
