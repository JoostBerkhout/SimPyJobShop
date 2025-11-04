import numpy as np
import pytest

from pyjobshop.Result import Result, SolveStatus
from pyjobshop.Solution import Solution
from simpyjobshop.SimResults import SimResults


def create_result(objective: float, status: str = "Optimal") -> Result:
    """
    Creates a mock Result object for testing.

    Parameters
    ----------
    objective : float
        The objective value.
    status : str, optional
        The solve status. Default is "Optimal".

    Returns
    -------
    Result
        A Result object with specified status and objective.
    """
    solve_status = SolveStatus(status)
    return Result(
        objective=objective,
        lower_bound=0.0,
        status=solve_status,
        runtime=1.0,
        best=Solution(tasks=[]),
    )


class TestSimResultsBasics:
    """
    Tests for basic SimResults functionality.
    """

    def test_init_empty(self):
        """
        Initializes with empty results list.
        """
        sim_results = SimResults()
        assert sim_results.num_results == 0
        assert len(sim_results) == 0

    def test_add_result(self):
        """
        Adds a single result correctly.
        """
        sim_results = SimResults()
        result = create_result(10.0)
        sim_results.add_result(result)

        assert sim_results.num_results == 1
        assert sim_results.num_optimal == 1

    def test_add_multiple_results(self):
        """
        Adds multiple results correctly.
        """
        sim_results = SimResults()
        results = [create_result(i) for i in range(5)]
        sim_results.add_results(results)

        assert sim_results.num_results == 5
        assert sim_results.num_optimal == 5

    def test_len(self):
        """
        __len__ returns correct number of results.
        """
        sim_results = SimResults()
        assert len(sim_results) == 0

        sim_results.add_result(create_result(1.0))
        assert len(sim_results) == 1

        sim_results.add_results([create_result(i) for i in range(3)])
        assert len(sim_results) == 4


class TestSimResultsCounts:
    """
    Tests for counting different result types.
    """

    def test_num_optimal(self):
        """
        Counts optimal results correctly.
        """
        sim_results = SimResults()
        sim_results.add_result(create_result(10.0, "Optimal"))
        sim_results.add_result(create_result(20.0, "Optimal"))
        sim_results.add_result(create_result(30.0, "Infeasible"))

        assert sim_results.num_optimal == 2

    def test_num_infeasible(self):
        """
        Counts infeasible results correctly.
        """
        sim_results = SimResults()
        sim_results.add_result(create_result(10.0, "Optimal"))
        sim_results.add_result(create_result(0.0, "Infeasible"))
        sim_results.add_result(create_result(0.0, "Infeasible"))

        assert sim_results.num_infeasible == 2

    def test_num_non_optimal(self):
        """
        Counts non-optimal (non-infeasible) results correctly.
        """
        sim_results = SimResults()
        sim_results.add_result(create_result(10.0, "Optimal"))
        sim_results.add_result(create_result(20.0, "Feasible"))
        sim_results.add_result(create_result(0.0, "Infeasible"))

        assert sim_results.num_non_optimal == 1

    def test_mixed_results_count(self):
        """
        Counts all result types correctly when mixed.
        """
        sim_results = SimResults()
        sim_results.add_result(create_result(10.0, "Optimal"))
        sim_results.add_result(create_result(20.0, "Optimal"))
        sim_results.add_result(create_result(30.0, "Feasible"))
        sim_results.add_result(create_result(0.0, "Infeasible"))

        assert sim_results.num_results == 4
        assert sim_results.num_optimal == 2
        assert sim_results.num_infeasible == 1
        assert sim_results.num_non_optimal == 1


class TestSimResultsStatistics:
    """
    Tests for statistical calculations on optimal results.
    """

    def test_mean_single_optimal(self):
        """
        Computes mean correctly for single optimal result.
        """
        sim_results = SimResults()
        sim_results.add_result(create_result(10.0))

        assert sim_results.mean == 10.0

    def test_mean_multiple_optimal(self):
        """
        Computes mean correctly for multiple optimal results.
        """
        sim_results = SimResults()
        sim_results.add_results([create_result(i) for i in [10, 20, 30]])

        assert sim_results.mean == 20.0

    def test_mean_ignores_infeasible(self):
        """
        Mean calculation ignores infeasible results.
        """
        sim_results = SimResults()
        sim_results.add_result(create_result(10.0, "Optimal"))
        sim_results.add_result(create_result(20.0, "Optimal"))
        sim_results.add_result(create_result(999.0, "Infeasible"))

        assert sim_results.mean == 15.0

    def test_mean_ignores_non_optimal(self):
        """
        Mean calculation ignores non-optimal results.
        """
        sim_results = SimResults()
        sim_results.add_result(create_result(10.0, "Optimal"))
        sim_results.add_result(create_result(20.0, "Optimal"))
        sim_results.add_result(create_result(999.0, "Feasible"))

        assert sim_results.mean == 15.0

    def test_mean_no_optimal(self):
        """
        Mean returns NaN when no optimal results exist.
        """
        sim_results = SimResults()
        sim_results.add_result(create_result(10.0, "Infeasible"))

        assert np.isnan(sim_results.mean)

    def test_variance_multiple_optimal(self):
        """
        Computes variance correctly for multiple optimal results.
        """
        sim_results = SimResults()
        sim_results.add_results([create_result(i) for i in [10, 20, 30]])

        expected_var = np.var([10, 20, 30])
        assert sim_results.variance == expected_var

    def test_variance_no_optimal(self):
        """
        Variance returns NaN when no optimal results exist.
        """
        sim_results = SimResults()
        sim_results.add_result(create_result(10.0, "Infeasible"))

        assert np.isnan(sim_results.variance)

    def test_std_multiple_optimal(self):
        """
        Computes standard deviation correctly.
        """
        sim_results = SimResults()
        sim_results.add_results([create_result(i) for i in [10, 20, 30]])

        expected_std = np.std([10, 20, 30])
        assert sim_results.std == expected_std

    def test_std_no_optimal(self):
        """
        Standard deviation returns NaN when no optimal results exist.
        """
        sim_results = SimResults()
        assert np.isnan(sim_results.std)


class TestSimResultsMinMax:
    """
    Tests for min/max calculations on optimal results.
    """

    def test_min_multiple_optimal(self):
        """
        Finds minimum objective value correctly.
        """
        sim_results = SimResults()
        sim_results.add_results([create_result(i) for i in [30, 10, 20, 40]])

        assert sim_results.min == 10.0

    def test_min_no_optimal(self):
        """
        Min returns NaN when no optimal results exist.
        """
        sim_results = SimResults()
        sim_results.add_result(create_result(10.0, "Infeasible"))

        assert np.isnan(sim_results.min)

    def test_max_multiple_optimal(self):
        """
        Finds maximum objective value correctly.
        """
        sim_results = SimResults()
        sim_results.add_results([create_result(i) for i in [30, 10, 20, 40]])

        assert sim_results.max == 40.0

    def test_max_no_optimal(self):
        """
        Max returns NaN when no optimal results exist.
        """
        sim_results = SimResults()
        assert np.isnan(sim_results.max)


class TestSimResultsQuantile:
    """
    Tests for quantile calculations on optimal results.
    """

    def test_quantile_median(self):
        """
        Computes median (0.5 quantile) correctly.
        """
        sim_results = SimResults()
        sim_results.add_results([create_result(i) for i in [10, 20, 30]])

        assert sim_results.quantile(0.5) == 20.0

    def test_quantile_min_max(self):
        """
        Quantiles 0 and 1 match min and max.
        """
        sim_results = SimResults()
        sim_results.add_results([create_result(i) for i in [10, 20, 30]])

        assert sim_results.quantile(0.0) == 10.0
        assert sim_results.quantile(1.0) == 30.0

    def test_quantile_no_optimal(self):
        """
        Quantile returns NaN when no optimal results exist.
        """
        sim_results = SimResults()
        assert np.isnan(sim_results.quantile(0.5))


class TestSimResultsPlotting:
    """
    Tests for histogram plotting functionality.
    """

    def test_plot_histogram_with_optimal(self):
        """
        Creates histogram successfully with optimal results.
        """
        sim_results = SimResults()
        sim_results.add_results([create_result(i) for i in range(10)])

        fig, ax = sim_results.plot_histogram()

        assert fig is not None
        assert ax is not None
        assert "Optimal" in ax.get_title()

    def test_plot_histogram_no_optimal_raises(self):
        """
        Raises ValueError when no optimal results for plotting.
        """
        sim_results = SimResults()
        sim_results.add_result(create_result(10.0, "Infeasible"))

        with pytest.raises(ValueError, match="No optimal results"):
            sim_results.plot_histogram()

    def test_plot_histogram_custom_bins(self):
        """
        Accepts custom bin parameter.
        """
        sim_results = SimResults()
        sim_results.add_results([create_result(i) for i in range(20)])

        fig, ax = sim_results.plot_histogram(bins=5)
        assert fig is not None

    def test_plot_histogram_without_stats(self):
        """
        Creates histogram without statistical lines.
        """
        sim_results = SimResults()
        sim_results.add_results([create_result(i) for i in range(10)])

        fig, ax = sim_results.plot_histogram(show_stats=False)
        assert fig is not None
        assert len(ax.get_legend_handles_labels()[0]) == 0


class TestSimResultsSummary:
    """
    Tests for summary string generation.
    """

    def test_summary_with_optimal(self):
        """
        Summary includes all statistics for optimal results.
        """
        sim_results = SimResults()
        sim_results.add_results([create_result(i) for i in [10, 20, 30]])

        summary = sim_results.summary()

        assert "Total simulations:" in summary
        assert "Optimal:" in summary
        assert "Mean:" in summary
        assert "Variance:" in summary

    def test_summary_no_optimal(self):
        """
        Summary indicates no optimal results available.
        """
        sim_results = SimResults()
        sim_results.add_result(create_result(10.0, "Infeasible"))

        summary = sim_results.summary()

        assert "No optimal results available" in summary

    def test_summary_mixed_results(self):
        """
        Summary shows correct counts for mixed result types.
        """
        sim_results = SimResults()
        sim_results.add_result(create_result(10.0, "Optimal"))
        sim_results.add_result(create_result(20.0, "Optimal"))
        sim_results.add_result(create_result(30.0, "Feasible"))
        sim_results.add_result(create_result(0.0, "Infeasible"))

        summary = sim_results.summary()

        assert "Total simulations:     4" in summary
        assert "Optimal:             2" in summary
        assert "Infeasible:          1" in summary
        assert "Non-optimal:         1" in summary


class TestSimResultsRepr:
    """
    Tests for string representation.
    """

    def test_repr_empty(self):
        """
        Repr shows correct counts for empty results.
        """
        sim_results = SimResults()
        repr_str = repr(sim_results)

        assert "total=0" in repr_str
        assert "optimal=0" in repr_str

    def test_repr_with_results(self):
        """
        Repr shows correct counts with mixed results.
        """
        sim_results = SimResults()
        sim_results.add_result(create_result(10.0, "Optimal"))
        sim_results.add_result(create_result(20.0, "Infeasible"))

        repr_str = repr(sim_results)

        assert "total=2" in repr_str
        assert "optimal=1" in repr_str
        assert "infeasible=1" in repr_str
