import pytest

from pyjobshop import Solution
from simpyjobshop.solvers.ortools.SolutionCallback import SolutionCallback


class TestSolutionCallback:
    """Tests for SolutionCallback.

    Focus on:
    - converter builds a Solution
    - user callback is invoked with the converter result
    - missing converter now raises RuntimeError
    - callback exceptions are caught and logged
    """

    def test_invokes_callback_with_converted_solution(self):
        calls: list[Solution] = []

        def user_callback(cb: SolutionCallback):
            assert cb.solution_convertor is not None
            sol = cb.solution_convertor(cb)
            assert isinstance(sol, Solution)
            calls.append(sol)

        cb = SolutionCallback(callback_fun=user_callback)

        def converter(_cb: SolutionCallback) -> Solution:
            return Solution([])

        cb.set_solution_convertor(converter)
        cb.on_solution_callback()

        assert len(calls) == 1
        assert isinstance(calls[0], Solution)

    def test_no_converter_set_raises_runtime_error(self):
        def user_callback(_cb: SolutionCallback):
            pass

        cb = SolutionCallback(callback_fun=user_callback)
        with pytest.raises(RuntimeError):
            cb.on_solution_callback()

    def test_exception_in_callback_is_caught(self, capsys):
        def user_callback(_cb: SolutionCallback):
            raise RuntimeError("Callback error!")

        cb = SolutionCallback(callback_fun=user_callback)

        def converter(_cb: SolutionCallback) -> Solution:
            return Solution([])

        cb.set_solution_convertor(converter)
        cb.on_solution_callback()
        captured = capsys.readouterr()
        assert "Callback error!" in captured.out
