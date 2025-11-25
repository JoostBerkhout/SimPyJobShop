import math
import time
import types

import matplotlib
import numpy as np

matplotlib.use("Agg")  # Use non-interactive backend for tests

from simpyjobshop.RandomModel import RandomModel
from simpyjobshop.SimResults import SimResults
from simpyjobshop.Simulator import Simulator


class _DummyStatus:
    def __init__(self, value: str):
        self.value = value


class _DummyResult:
    def __init__(self, objective: float, status: str):
        self.objective = objective
        self.status = _DummyStatus(status)


class TestSimulatorForwards:
    """Simple tests that Simulator forwards properties and helpers
    to the contained SimResults instance.

    These tests avoid relying on the full `pyjobshop.Result` class and
    instead use small dummy objects with the same public attributes
    used by `SimResults` (``objective`` and ``status.value``).
    """

    def setup_method(self):
        # Create a minimal RandomModel substitute — RandomModel is only
        # required by the Simulator constructor; using a real instance
        # is fine because we don't call simulate() in these tests.
        self.rand_model = RandomModel()
        # Create a trivial solution object; Simulator only stores it.
        self.solution = types.SimpleNamespace()
        self.sim = Simulator(self.rand_model, self.solution)

    def test_forward_counts_and_stats(self):
        # Prepare results: two optimal, one infeasible, one non-optimal
        results = [
            _DummyResult(10.0, "Optimal"),
            _DummyResult(12.0, "Optimal"),
            _DummyResult(5.0, "Infeasible"),
            _DummyResult(8.0, "Feasible"),
        ]
        # Add results via SimResults API
        for r in results:
            self.sim.results.add_result(r)

        # Counts
        assert self.sim.num_results == 4
        assert self.sim.num_optimal == 2
        assert self.sim.num_infeasible == 1
        assert self.sim.num_non_optimal == 1

        # Statistics (only optimal considered)
        optimal_vals = np.array([10.0, 12.0])
        assert math.isclose(self.sim.mean, float(np.mean(optimal_vals)))
        assert math.isclose(self.sim.variance, float(np.var(optimal_vals)))
        assert math.isclose(self.sim.std, float(np.std(optimal_vals)))
        assert math.isclose(self.sim.min, float(np.min(optimal_vals)))
        assert math.isclose(self.sim.max, float(np.max(optimal_vals)))

    def test_quantile_and_summary_and_plot(self):
        # Clear results and add three optimal results
        self.sim.results = SimResults()
        self.sim.results.add_results(
            [
                _DummyResult(1.0, "Optimal"),
                _DummyResult(2.0, "Optimal"),
                _DummyResult(3.0, "Optimal"),
            ]
        )

        # Quantiles
        assert self.sim.quantile(0.0) == 1.0
        assert self.sim.quantile(0.5) == 2.0
        assert self.sim.quantile(1.0) == 3.0

        # Number of optimal simulations
        assert self.sim.num_sims == 3

        # Summary should contain key phrases and numbers
        summary = self.sim.summary()
        assert "Total simulations" in summary
        assert "Optimal" in summary
        assert "Mean" in summary

        # Plotting should return a (fig, ax) tuple
        # Prevent GUI backends from trying to show figures in tests by
        # temporarily patching `plt.show` to a no-op. Restore it after
        # the call to avoid side effects for other tests.
        # TODO: Perhaps a bit overkill
        import matplotlib.pyplot as plt

        original_show = plt.show
        plt.show = lambda *a, **k: None
        try:
            fig_ax = self.sim.plot_histogram(bins=3, show_stats=False)
        finally:
            plt.show = original_show

        assert isinstance(fig_ax, tuple)
        fig, ax = fig_ax
        # Basic checks on the axes
        assert hasattr(ax, "hist")
        # Close figure to avoid resource warnings
        plt.close(fig)

    def test_time_limit_reached(self):
        assert Simulator.time_limit_reached(time.time() - 2.0, 0.5)
        assert not Simulator.time_limit_reached(time.time(), 2.0)
        assert not Simulator.time_limit_reached(time.time(), None)

    def test_simulate_behavior(self):
        # Test simulate: patch rand_model.solve to return dummy results
        called = []

        def fake_solve(*args, **kwargs):
            called.append(1)
            return _DummyResult(42.0 + len(called), "Optimal")

        # Patch set_random_data to a no-op
        self.sim.rand_model.set_random_data = lambda: None
        self.sim.rand_model.solve = fake_solve

        # Run 3 simulations
        self.sim.results = SimResults()
        self.sim.simulate(num_sims=3)
        assert self.sim.num_results == 3
        assert self.sim.num_sims == 3
        expected_objectives = [43.0, 44.0, 45.0]
        for i, res in enumerate(self.sim.results):
            assert res.objective == expected_objectives[i]

        # Run simulate with immediate time limit (0) -> should not add
        self.sim.results = SimResults()
        called.clear()
        self.sim.simulate(num_sims=5, time_limit=0)
        assert self.sim.num_results == 0

    def test_plot_histogram_raises_on_no_optimal(self):
        # When no optimal results exist, plot_histogram should raise
        self.sim.results = SimResults()
        # add an infeasible result only
        self.sim.results.add_result(_DummyResult(1.0, "Infeasible"))
        import pytest

        with pytest.raises(ValueError):
            # no need to patch plt.show: error raised before plotting
            self.sim.plot_histogram()
