import random
from typing import Any

from pydantic import Field

from pyjobshop import Solution
from simpyjobshop import RandomModel
from simpyjobshop.simheuristics.config import (
    DEFAULT_RUN_CONFIG,
    BaseConfig,
    RunConfig,
)
from simpyjobshop.simheuristics.EliteSolution import EliteSolution
from simpyjobshop.simheuristics.Simheuristic import Simheuristic
from simpyjobshop.simheuristics.SolutionCallback import SolutionCallback


def _default_det_reprs() -> list[str | float]:
    return ["mean"]


class DynamicSimheuristicConfig(BaseConfig):
    """
    Configuration for DynamicSimheuristic simheuristic.

    Attributes
    ----------
    num_sims : int
        Number of simulations per elite solution.
        Default ``25``.
    max_size_elite_set : int | None
        Maximum number of elite solutions to maintain.
        ``None`` means no limit. Default ``None``.
    score_finding_new_elite : int
        Score increment when finding a better worst elite.
        Default ``1``.
    score_finding_new_best : int
        Score increment when finding a new best elite.
        Default ``2``.
    init_score : int
        Minimum and initial score per deterministic model.
        Default ``1``.
    max_time_per_cp_solve : int | float
        Max time budget per deterministic solve call.
        Default ``1.0``.
    det_reprs : list[str | float]
        Deterministic representations to switch between.
        Allowed values are ``"mean"`` and quantiles in [0, 1].
        Default ``["mean"]``.
    frac_budget_final_elites_sim : float
        Fraction of time budget for final elite simulations.
        Default ``0.0``.
    """

    num_sims: int = 25
    max_size_elite_set: int | None = None
    score_finding_new_elite: int = 1
    score_finding_new_best: int = 2
    init_score: int = 1
    max_time_per_cp_solve: int | float = 1.0
    det_reprs: list[str | float] = Field(default_factory=_default_det_reprs)
    frac_budget_final_elites_sim: float = 0.0


class DynamicSimheuristic(Simheuristic):
    """Dynamic simheuristic with score-based model switching.

    Parameters
    ----------
    config : DynamicSimheuristicConfig
        Algorithm settings.
    """

    def __init__(self, config: DynamicSimheuristicConfig):
        super().__init__(config)
        self.config: DynamicSimheuristicConfig = config

    def run(
        self,
        random_model: RandomModel,
        run_config: RunConfig = DEFAULT_RUN_CONFIG,
        run_name: str | None = None,
        wandb_kwargs: dict[str, Any] | None = None,
    ) -> EliteSolution | None:
        """Execute the algorithm and return best elite by mean.

        Parameters
        ----------
        random_model : RandomModel
            Model to optimize and simulate.
        run_config : RunConfig, optional
            Run configuration. If not provided, uses default configuration.
        run_name : str | None
            Optional name for the run.
        wandb_kwargs : dict[str, Any] | None
            Extra args forwarded to `wandb.init`.

        Returns
        -------
        EliteSolution | None
            Best elite by mean, if any.
        """
        self._init_run(run_config, run_name, wandb_kwargs)
        self._find_elites(random_model, run_config)
        self._final_sims_elites(self._get_sim_time_left(run_config.time_limit))
        self._finish_run()
        return self.elite_set.get_best_mean_solution()

    def _find_elites(self, random_model: RandomModel, run_config: RunConfig):
        """Find elites by dynamically switching deterministic models.

        Parameters
        ----------
        random_model : RandomModel
            Model optimized under changing deterministic representations.
        run_config : RunConfig
            Run settings incl. time and workers.
        """
        self.logger.log_event("Start finding elites.")
        det_reprs = self.config.det_reprs
        if not det_reprs:
            raise ValueError("det_reprs must contain at least one value.")
        scores = {det_repr: self.config.init_score for det_repr in det_reprs}
        elite_tracker = {
            "best_mean": float("inf"),
            "worst_mean": float("inf"),
        }

        time_det_opt = self._get_time_det_opt(run_config.time_limit)
        current_solution: Solution | None = None

        while True:
            remaining_time = time_det_opt - self._time_spent_in_run
            if remaining_time <= 0:
                break

            model_key = self._select_weighted_random_key(scores)
            random_model.set_data(model_key)

            cp_time_limit = min(
                remaining_time,
                self.config.max_time_per_cp_solve,
            )
            self.logger.log_event(
                f"Starting solve on {model_key} with scores {scores}."
            )
            callback = SolutionCallback(
                self._create_callback_fun(random_model, self, model_key)
            )
            result = self._deterministic_optimization(
                model=random_model,
                time_limit=cp_time_limit,
                num_workers=run_config.num_workers,
                initial_solution=current_solution,
                callback=callback,
            )

            if result.best is not None:
                current_solution = result.best

            self._update_scores(scores, model_key, elite_tracker)

        self.logger.log_event("Finished finding elites.")

    @staticmethod
    def _select_weighted_random_key(
        scores: dict[str | float, int],
    ) -> str | float:
        """Select model key with probability proportional to its score."""
        keys, weights = zip(*scores.items(), strict=True)
        if any(weight < 0 for weight in weights):
            raise ValueError("Score weights must be non-negative.")
        total = sum(weights)
        if total == 0:
            raise ValueError("Ensure not all scores are zero.")
        return random.choices(keys, weights=weights, k=1)[0]

    def _update_scores(
        self,
        scores: dict[str | float, int],
        model_key: str | float,
        elite_tracker: dict[str, float],
    ):
        """Update score of the selected model based on elite improvements."""
        best = self.elite_set.get_best_mean_solution()
        worst = self.elite_set.get_worst_mean_solution()
        if best is None or worst is None:
            self.logger.log_event("No elites available yet; keeping scores.")
            return

        if best.mean < elite_tracker["best_mean"]:
            score_change = self.config.score_finding_new_best
            elite_tracker["best_mean"] = best.mean
            elite_tracker["worst_mean"] = worst.mean  # by def. <= old worst
        elif worst.mean < elite_tracker["worst_mean"]:
            score_change = self.config.score_finding_new_elite
            elite_tracker["worst_mean"] = worst.mean
        else:
            score_change = -self.config.init_score

        scores[model_key] = max(
            scores[model_key] + score_change, self.config.init_score
        )

    @staticmethod
    def _create_callback_fun(
        random_model: RandomModel,
        simheuristic: "DynamicSimheuristic",
        model_key: str | float,
    ):
        """Create callback invoked when a new solution is found."""

        def callback_fun(cb: SolutionCallback):
            simheuristic.logger.log_event("Solution callback triggered.")
            assert cb.solution_convertor is not None
            solution = cb.solution_convertor(cb)
            new_solution = simheuristic.elite_set.is_new_schedule(solution)

            if new_solution:
                simheuristic.logger.log_metric("Objective", cb.objective_value)
                new_elite = simheuristic._create_and_sim_elite(
                    solution=solution,
                    rand_model=random_model,
                    num_sims=simheuristic.config.num_sims,
                    meta_data={
                        "objective": cb.objective_value,
                        "time_spent": simheuristic._time_spent_in_run,
                        "det_model": model_key,
                    },
                )
                simheuristic._add_new_elite(
                    new_elite, simheuristic.config.max_size_elite_set
                )
            else:
                simheuristic.logger.log_event(
                    "Solution callback: solution already in elite set."
                )

        return callback_fun

    def _get_time_det_opt(self, time_limit: float) -> float:
        """Budget for deterministic optimization."""
        frac_det_opt = 1 - self.config.frac_budget_final_elites_sim
        return frac_det_opt * time_limit

    def _get_time_final_sims(self, time_limit: float) -> float:
        """Budget for final elite simulations."""
        return self.config.frac_budget_final_elites_sim * time_limit

    def _get_sim_time_left(self, time_limit: float) -> float:
        """Remaining time allowed for final elite simulations."""
        remaining_time = time_limit - self._time_spent_in_run
        time_final_sims = self._get_time_final_sims(time_limit)
        rem_time_final_sims = min(time_final_sims, remaining_time)
        return rem_time_final_sims
