from typing import Callable, TypeAlias

from ortools.sat.python.cp_model import (
    CpSolverSolutionCallback,
)

from pyjobshop import Solution

CallbackFun: TypeAlias = Callable[["SolutionCallback"], None]
SolutionConverter: TypeAlias = Callable[[CpSolverSolutionCallback], Solution]


class SolutionCallback(CpSolverSolutionCallback):
    """Callback for OR-Tools CP-SAT that invokes a user function on each
    solution.

    The user callback receives `self` (SolutionCallback instance) and can
    call `self.solution_convertor(self)` to obtain the current solution.

    Parameters
    ----------
    callback_fun : CallbackFun
        Function to call with self on each new solution.
    """

    def __init__(self, callback_fun: CallbackFun):
        super().__init__()
        self.callback_fun = callback_fun
        self.solution_convertor: SolutionConverter | None = None

    def set_solution_convertor(self, solution_convertor: SolutionConverter):
        """Set the converter that builds a `Solution` from the callback.

        Parameters
        ----------
        solution_convertor : SolutionConverter
            Function that converts the current callback state into a
            `Solution`.
        """
        self.solution_convertor = solution_convertor

    def on_solution_callback(self):
        """Invoke the user callback for each new solution found.

        Notes
        -----
        Exceptions are caught to prevent the solver from continuing
        indefinitely.
        """
        if self.solution_convertor is None:
            raise RuntimeError(
                "SolutionCallback: no solution converter set. Call "
                "set_solution_convertor() before solving."
            )
        try:
            self.callback_fun(self)
        except Exception as e:
            print(
                f"An error occurred in on_solution_callback(). We catch it"
                f" because else it will continue indefinitely. Msg: {e}"
            )
            return
