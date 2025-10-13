import textwrap
from importlib.metadata import version

from pyjobshop.ProblemData import ProblemData
from pyjobshop.Result import Result
from pyjobshop.Solution import Solution
from simpyjobshop.solvers.ortools.SimCPModel import SimCPModel


def solve(
    data: ProblemData,
    solver: str = "ortools",
    time_limit: float = float("inf"),
    display: bool = False,
    num_workers: int | None = None,
    initial_solution: Solution | None = None,
    fix_solution: Solution | None = None,
    exclude_solutions: list[Solution] | None = None,
    callback: object | None = None,
    **kwargs,
) -> Result:
    """
    Solves the given problem data instance.

    Parameters
    ----------
    data
        The problem data instance.
    solver
        The solver to use. Either ``'ortools'`` (default) or ``'cpoptimizer'``.
    time_limit
        The time limit for the solver in seconds. Default ``float('inf')``.
    display
        Whether to display the solver output. Default ``False``.
    num_workers
        The number of workers to use for parallel solving. If not specified,
        the default of the selected solver is used, which is typically the
        number of available CPU cores.
    initial_solution
        An initial solution to start the solver from. Default is no solution.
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

    Raises
    ------
    ModuleNotFoundError
        If CP Optimizer is chosen but its dependencies are not installed.
    """
    if solver not in ["ortools", "cpoptimizer"]:
        raise ValueError(f"Unknown solver choice: {solver}.")

    if display:
        print(f"SimPyJobShop v{version('simpyjobshop')}\n")
        print("Solving an instance with:")
        print(textwrap.indent(str(data), "    ") + "\n")
        print("Additional SimPyJobShop solve setting(s):")
        if fix_solution is not None:
            print("A given solution will be fixed (variables will be locked).")
        if exclude_solutions is not None and len(exclude_solutions) > 0:
            print(f"{len(exclude_solutions)} solution(s) will be excluded.")
        if initial_solution is not None:
            print("Initial solution provided for warm start.\n")
        if callback is not None:
            print(f"A callback of type {type(callback)} is used.\n")
        print(" START SOLVER LOG ".center(79, "="))

    if solver == "ortools":
        cp_model = SimCPModel(data)
    else:
        raise NotImplementedError(
            "CP Optimizer support is not implemented.",
        )
        # TODO: Do we want to support CP Optimizer?
        # from pyjobshop.solvers.cpoptimizer import (
        #     CPModel as CPOptimizerModel,
        #     )
        #
        # cp_model = CPOptimizerModel(data)  # type: ignore

    result = cp_model.solve(
        time_limit,
        display,
        num_workers,
        initial_solution,
        fix_solution,
        exclude_solutions,
        callback,
        **kwargs,
    )

    if display:
        print(" END SOLVER LOG ".center(79, "="))

    return result
