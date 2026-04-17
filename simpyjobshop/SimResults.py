from typing import List

import matplotlib.pyplot as plt
import numpy as np

from pyjobshop.Result import Result


class SimResults:
    """
    Stores and analyzes simulation results from multiple solver runs.

    This class collects Result objects from simulation runs and provides
    statistical analysis (mean, variance) and visualization (histograms).
    Only optimal results are considered for statistical calculations;
    infeasible and non-optimal results are automatically filtered out.

    Attributes
    ----------
    results : List[Result]
        All Result objects from simulation runs.
    """

    def __init__(self):
        self.results: List[Result] = []

    def __iter__(self):
        """
        Iterate over stored Result objects.
        """
        return iter(self.results)

    def add_result(self, result: Result):
        """
        Adds a single Result object to the collection.

        Parameters
        ----------
        result : Result
            A Result object from a solver run.
        """
        self.results.append(result)

    def add_results(self, results: List[Result]):
        """
        Adds multiple Result objects to the collection.

        Parameters
        ----------
        results : List[Result]
            A list of Result objects from solver runs.
        """
        self.results.extend(results)

    def _get_optimal_objectives(self) -> np.ndarray:
        """
        Extracts objective values from optimal results only.

        Filters out infeasible and non-optimal results, returning only
        objective values from results with "Optimal" status.

        Returns
        -------
        np.ndarray
            Array of objective values from optimal results. Empty array
            if no optimal results exist.
        """
        optimal_objectives = [
            result.objective
            for result in self.results
            if result.status.value == "Optimal"
        ]
        return np.array(optimal_objectives)

    @property
    def num_results(self) -> int:
        """
        Returns the total number of results (including non-optimal).

        Returns
        -------
        int
            Total number of Result objects stored.
        """
        return len(self.results)

    @property
    def num_optimal(self) -> int:
        """
        Returns the number of optimal results.

        Returns
        -------
        int
            Number of results with "Optimal" status.
        """
        return sum(
            1 for result in self.results if result.status.value == "Optimal"
        )

    @property
    def num_infeasible(self) -> int:
        """
        Returns the number of infeasible results.

        Returns
        -------
        int
            Number of results with "Infeasible" status.
        """
        return sum(
            1 for result in self.results if result.status.value == "Infeasible"
        )

    @property
    def num_non_optimal(self) -> int:
        """
        Returns the number of non-optimal results (excluding infeasible).

        Returns
        -------
        int
            Number of results that are neither optimal nor infeasible.
        """
        return self.num_results - self.num_optimal - self.num_infeasible

    @property
    def mean(self) -> float:
        """
        Computes the mean of optimal objective values.

        Only optimal results are included in the calculation. Returns
        NaN if no optimal results exist.

        Returns
        -------
        float
            Mean objective value, or np.nan if no optimal results.
        """
        objectives = self._get_optimal_objectives()
        return np.mean(objectives) if len(objectives) > 0 else np.nan

    @property
    def variance(self) -> float:
        """
        Computes the variance of optimal objective values.

        Only optimal results are included in the calculation. Returns
        NaN if no optimal results exist.

        Returns
        -------
        float
            Variance of objective values, or np.nan if no optimal results.
        """
        objectives = self._get_optimal_objectives()
        return np.var(objectives) if len(objectives) > 0 else np.nan

    @property
    def std(self) -> float:
        """
        Computes the standard deviation of optimal objective values.

        Only optimal results are included in the calculation. Returns
        NaN if no optimal results exist.

        Returns
        -------
        float
            Standard deviation of objective values, or np.nan if no
            optimal results.
        """
        objectives = self._get_optimal_objectives()
        return np.std(objectives) if len(objectives) > 0 else np.nan

    @property
    def min(self) -> float:
        """
        Returns the minimum optimal objective value.

        Returns
        -------
        float
            Minimum objective value, or np.nan if no optimal results.
        """
        objectives = self._get_optimal_objectives()
        return np.min(objectives) if len(objectives) > 0 else np.nan

    @property
    def max(self) -> float:
        """
        Returns the maximum optimal objective value.

        Returns
        -------
        float
            Maximum objective value, or np.nan if no optimal results.
        """
        objectives = self._get_optimal_objectives()
        return np.max(objectives) if len(objectives) > 0 else np.nan

    def quantile(self, q: float) -> float:
        """
        Computes the q-th quantile of optimal objective values.

        Parameters
        ----------
        q : float
            Quantile to compute, must be between 0 and 1.

        Returns
        -------
        float
            The q-th quantile, or np.nan if no optimal results.
        """
        objectives = self._get_optimal_objectives()
        if len(objectives) > 0:
            return float(np.quantile(objectives, q))
        return np.nan

    def plot_histogram(
        self,
        bins: int | str = "auto",
        title: str = "Distribution of Optimal Objective Values",
        xlabel: str = "Objective Value",
        ylabel: str = "Frequency",
        figsize: tuple[float, float] = (10, 6),
        show_stats: bool = True,
        **kwargs,
    ):
        """
        Plots a histogram of optimal objective values.

        Only optimal results are included in the histogram. Optionally
        displays mean and 95% confidence interval as vertical lines.

        Parameters
        ----------
        bins : int or str, optional
            Number of bins or binning strategy. Default is "auto".
        title : str, optional
            Plot title. Default shows it's for optimal objectives.
        xlabel : str, optional
            X-axis label. Default is "Objective Value".
        ylabel : str, optional
            Y-axis label. Default is "Frequency".
        figsize : tuple[float, float], optional
            Figure size as (width, height). Default is (10, 6).
        show_stats : bool, optional
            Whether to show mean and 95% CI lines. Default is True.
        **kwargs
            Additional arguments passed to plt.hist().

        Returns
        -------
        tuple
            (fig, ax) matplotlib figure and axes objects.

        Raises
        ------
        ValueError
            If no optimal results are available for plotting.
        """
        objectives = self._get_optimal_objectives()

        if len(objectives) == 0:
            raise ValueError(
                "No optimal results available for plotting. "
                f"Results: {self.num_results} total, "
                f"{self.num_infeasible} infeasible, "
                f"{self.num_non_optimal} non-optimal."
            )

        # Create figure and plot histogram
        fig, ax = plt.subplots(figsize=figsize)
        ax.hist(objectives, bins=bins, edgecolor="black", **kwargs)

        # Add mean and 95% CI lines if requested
        if show_stats:
            mean_val = self.mean
            margin = 1.96 * self.std / np.sqrt(self.num_optimal)
            ci_lower = mean_val - margin
            ci_upper = mean_val + margin

            ax.axvline(
                mean_val,
                color="red",
                linestyle="--",
                linewidth=2,
                label=f"Mean: {mean_val:.2f}",
            )
            ax.axvline(
                ci_lower,
                color="orange",
                linestyle=":",
                linewidth=1.5,
                label=f"95% CI: [{ci_lower:.2f}, {ci_upper:.2f}]",
            )
            ax.axvline(
                ci_upper,
                color="orange",
                linestyle=":",
                linewidth=1.5,
            )
            ax.legend()

        # Set labels and title
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title}\n(n={self.num_optimal} optimal results)")
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        return fig, ax

    def summary(self) -> str:
        """
        Returns a summary string of the simulation results.

        Returns
        -------
        str
            Multi-line summary with statistics and result counts.
        """
        objectives = self._get_optimal_objectives()

        summary_lines = [
            "Simulation Results Summary",
            "=" * 50,
            f"Total simulations:     {self.num_results}",
            f"  Optimal:             {self.num_optimal}",
            f"  Infeasible:          {self.num_infeasible}",
            f"  Non-optimal:         {self.num_non_optimal}",
            "",
            "Statistics (optimal results only):",
            "-" * 50,
        ]

        if len(objectives) > 0:
            summary_lines.extend(
                [
                    f"  Mean:                {self.mean:.4f}",
                    f"  Std deviation:       {self.std:.4f}",
                    f"  Variance:            {self.variance:.4f}",
                    f"  Min:                 {self.min:.4f}",
                    f"  Max:                 {self.max:.4f}",
                    f"  Median:              {self.quantile(0.5):.4f}",
                ]
            )
        else:
            summary_lines.append("  No optimal results available")

        return "\n".join(summary_lines)

    def __repr__(self) -> str:
        """
        Returns a string representation of the SimResults object.

        Returns
        -------
        str
            Brief summary of stored results.
        """
        return (
            f"SimResults(total={self.num_results}, "
            f"optimal={self.num_optimal}, "
            f"infeasible={self.num_infeasible}, "
            f"non_optimal={self.num_non_optimal})"
        )

    def __len__(self) -> int:
        """
        Returns the total number of results.

        Returns
        -------
        int
            Total number of Result objects stored.
        """
        return self.num_results
