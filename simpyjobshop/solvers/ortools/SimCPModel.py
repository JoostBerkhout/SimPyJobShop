from collections import defaultdict
from itertools import pairwise

from ortools.sat.python.cp_model import CpSolver, CpSolverSolutionCallback

from pyjobshop.Result import Result
from pyjobshop.Solution import Solution
from pyjobshop.solvers.ortools import CPModel


class SimCPModel(CPModel):
    """
    Wrapper around the CPModel for ortools that provides the same solving
    capabilities but also allows for fixing a solution, excluding solutions
    and a solver callback.

    Warns
    -----
    UserWarning
        If an ambiguous order is detected, a warning is emitted.
    """

    def fix_solution(self, solution: Solution):
        """
        Fixes the order and mode-assignments of tasks in the model based on
        the given solution.

        TODO: Perhaps warning concerning project scheduling?

        Parameters
        ----------
        solution
            The solution to fix the model to.
        """

        model, variables = self._model, self._variables

        # Fix presence and mode-assignments if present
        for task_idx, task in enumerate(solution.tasks):
            var = variables.task_vars[task_idx]
            model.add(var.present == task.present)
            if task.present:
                mode_idx = task.mode
                mode_var = variables.mode_vars[mode_idx]
                model.add(mode_var == 1)

        # Fix order per resource
        schedule_per_resource = SimCPModel.find_schedule_per_resource(solution)
        for _schedule in schedule_per_resource.values():
            for idx1, idx2 in zip(_schedule[:-1], _schedule[1:], strict=True):
                var1 = variables.task_vars[idx1]
                var2 = variables.task_vars[idx2]
                model.add(var1.end <= var2.start)

    @staticmethod
    def find_schedule_per_resource(solution: Solution) -> dict[int, list[int]]:
        """
        Returns a mapper from resource indices to order of task indices.
        Non-present tasks are not included in the mapper.

        This function caches the computed schedule on the provided
        ``Solution`` instance in a new private attribute named
        ``_schedule_per_resource`` to avoid repeated recomputation.
        Storing the cache on the instance is a pragmatic decision that
        avoids changing PyJobShop's Solution API. Callers that need a
        fresh mapping must delete the attribute
        (``del solution._schedule_per_resource``) before
        calling this function again.

        Warnings:

        - In case resources can work on multiple tasks at the same time,
        this function still sets the order based on the midpoints of the tasks
        despite that it induces no ordering per se.

        - If two tasks have the exact same start and end time, their order is
        ambiguous and this function will just pick an order.
        TODO: Warn the user in this case just as exclude_solution?
            It feels annoying to deal with the 0 task-durations...

        Parameters
        ----------
        solution
            The solution to extract the schedule from.

        Returns
        -------
        dict[int, list[int]]
            Mapper from resource indices to the ordered list of task indices.

        Notes
        -----
        The cache assumes the ``solution`` object is not mutated after
        caching. If task times/presence change, callers should delete the
        ``solution._schedule_per_resource`` attribute before calling this
        function to force recomputation.
        """

        # Return cached value if present.
        if hasattr(solution, "_schedule_per_resource"):
            return solution._schedule_per_resource

        schedule_per_resource: dict[int, list[int]] = defaultdict(list)

        # Group tasks by resource
        for task_idx, task in enumerate(solution.tasks):
            if not task.present:
                continue
            for resource_idx in task.resources:
                schedule_per_resource[resource_idx].append(task_idx)

        # Sort tasks per resource by their midpoints (start + end) / 2
        # (to ensure zero duration tasks are sorted correctly)
        midpoints = [(t.start + t.end) / 2 for t in solution.tasks]
        for resource_idx, task_indices in schedule_per_resource.items():
            schedule_per_resource[resource_idx] = sorted(
                task_indices, key=lambda idx: midpoints[idx]
            )
            for task1, task2 in pairwise(schedule_per_resource[resource_idx]):
                SimCPModel.ambiguous_task_order(solution, task1, task2)

        # Cache the computed schedule on the solution for future calls.
        solution._schedule_per_resource = schedule_per_resource

        return schedule_per_resource

    def exclude_solutions(self, solutions: list[Solution]):
        """
        Excludes the given solutions from the model.

        Parameters
        ----------
        solutions
            The solutions to exclude.

        Warns
        -----
        UserWarning
            If an ambiguous order is detected, a warning is emitted.
        """
        for solution in solutions:
            self.exclude_solution(solution)

    def exclude_solution(self, solution: Solution):
        """
        Adds constraints to exclude the solution.

        Parameters
        ----------
        solution
            The solutions to exclude.

        Warns
        -----
        UserWarning
            If an ambiguous order is detected, a warning is emitted.
        """
        sol_id = id(solution)
        variables = self._variables

        # Find bool vars to check if a new mode is used
        new_mode_vars = []
        for task_idx, task in enumerate(solution.tasks):
            if task.present:
                # If a task is not using its previous mode -> new solution
                # (due to mode change or the task becoming non-present)
                mode_idx = task.mode
                mode_var = variables.mode_vars[mode_idx]
                new_mode_vars.append(~mode_var)
            else:
                # If a non-present task becomes present -> new solution
                # (note that a present task must select a mode)
                task_var = variables.task_vars[task_idx]
                new_mode_vars.append(task_var.present)

        # Find bool vars to check if a new order is used on a resource
        schedule = SimCPModel.find_schedule_per_resource(solution)
        new_order_vars = []
        for res_idx, res_schedule in schedule.items():
            for task1, task2 in pairwise(res_schedule):
                if SimCPModel.ambiguous_task_order(solution, task1, task2):
                    # TODO: I do not like this, but not sure what else to do.
                    continue  # Ambiguous order of tasks, so skip constraint
                task_var1 = variables.task_vars[task1]
                task_var2 = variables.task_vars[task2]
                new_order_var = self._model.new_bool_var(
                    f"sol_{sol_id}_res_{res_idx}_tasks_{task1}_{task2}_order"
                )
                twice_midpoint1 = task_var1.start + task_var1.end
                twice_midpoint2 = task_var2.start + task_var2.end
                new_order = twice_midpoint1 >= twice_midpoint2
                self._model.add(new_order).only_enforce_if(new_order_var)
                new_order_vars.append(new_order_var)

        self._model.add_at_least_one(new_mode_vars + new_order_vars)

    @staticmethod
    def ambiguous_task_order(
        solution: Solution, task1: int, task2: int
    ) -> bool:
        """
        Check whether two tasks have ambiguous order.

        Two tasks are considered ambiguous if they have the same start and end
        time on the same resource. If this occurs, it is assumed that swapping
        the order of the two tasks leads to an equivalent schedule. However,
        this assumption may not hold when, for example, sequence-dependent
        setup times are present.

        Parameters
        ----------
        solution
            The solution object containing task scheduling information.
        task1
            First task index.
        task2
            Second task index.

        Returns
        -------
        bool
            True if the tasks have an ambiguous order, False otherwise.

        Warns
        -----
        UserWarning
            If an ambiguous order is detected, a warning is emitted.
        """
        task1_data = solution.tasks[task1]
        task2_data = solution.tasks[task2]

        if task1_data.start != task2_data.start:
            return False
        if task1_data.end != task2_data.end:
            return False

        import warnings

        warnings.warn(
            f"Ambiguous task order detected: tasks {task1} and {task2} have"
            f" the same start and end time on the same resource. It is "
            f"assumed that swapping their order yields an equivalent "
            f"schedule. However, this assumption may not hold when, for "
            f"example, sequence-dependent setup times are present.",
            UserWarning,
            stacklevel=2,
        )
        return True

    def solve(
        self,
        time_limit: float = float("inf"),
        display: bool = False,
        num_workers: int | None = None,
        initial_solution: Solution | None = None,
        fix_solution: Solution | None = None,
        exclude_solutions: list[Solution] | None = None,
        callback: CpSolverSolutionCallback | None = None,
        **kwargs,
    ) -> Result:
        """
        Solves the given problem data instance with Google OR-Tools.

        Parameters
        ----------
        time_limit
            The time limit for the solver in seconds.
        display
            Whether to display the solver output. Default ``False``.
        num_workers
            The number of workers to use for parallel solving. If not set, all
            available CPU cores are used.
        initial_solution
            Initial solution to start the solver from. Default is no solution.
        fix_solution
            A solution to fix the model to. Default is no solution.
        exclude_solutions
            A list of solutions to exclude from the model. Default is none.
        callback
            A callback that can be given to the solver.
        kwargs
            Additional parameters passed to the solver.

        Returns
        -------
        Result
            A Result object containing the best found solution and additional
            information about the solver run.
        """
        if initial_solution is not None:
            self._variables.warmstart(initial_solution)

        if fix_solution is not None:
            self.fix_solution(fix_solution)

        if exclude_solutions is not None:
            self.exclude_solutions(exclude_solutions)

        params = {
            "max_time_in_seconds": time_limit,
            "log_search_progress": display,
            # 0 means using all available CPU cores.
            "num_workers": num_workers if num_workers is not None else 0,
        }
        params.update(kwargs)  # this will override existing parameters!

        solver = CpSolver()
        for key, value in params.items():
            setattr(solver.parameters, key, value)

        status_code = solver.solve(self._model, callback)
        status = solver.status_name(status_code)
        objective_value = solver.objective_value

        if status in ["OPTIMAL", "FEASIBLE"]:
            solution = self._convert_to_solution(solver)
        else:
            # No feasible solution found due to infeasibility or time limit.
            solution = Solution([])
            objective_value = float("inf")

        return Result(
            objective=objective_value,
            lower_bound=solver.best_objective_bound,
            status=self._get_solve_status(status),
            runtime=solver.wall_time,
            best=solution,
        )
