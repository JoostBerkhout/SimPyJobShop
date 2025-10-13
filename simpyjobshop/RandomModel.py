import inspect
from itertools import chain
from typing import Any, Callable, Dict, Iterable, Tuple

from pyjobshop import MAX_VALUE, Model, Result, Solution
from simpyjobshop import solve
from simpyjobshop.DiscreteRV import DiscreteRV
from simpyjobshop.RandomEntity import (
    RandomEntity,
    RandomJob,
    RandomSetupTime,
    RandomTask,
)


class RandomModel(Model):
    """
    Extension of PyJobShop Model to support random job, task, and setup times.
    """

    def __init__(self):
        super().__init__()
        # TODO: Do we really need the dicts here?
        self.job_to_rand_job: dict[int, RandomJob] = {}
        self.task_to_rand_task: dict[int, RandomTask] = {}
        self.rand_setup_times: dict[int, RandomSetupTime] = {}

    @property
    def all_random_entities(self) -> Iterable[RandomEntity]:
        return chain(
            self.job_to_rand_job.values(),
            self.task_to_rand_task.values(),  # type: ignore
            self.rand_setup_times.values(),  # type: ignore
        )

    # TODO: Implement RandomModel.copy()
    # def copy(self):
    #     new_model = RandomModel()
    #
    #     for rand_job in self.job_to_rand_job.values():
    #         new_rand_job = new_model.add_job(
    #             duration=rand_job.distributions["duration"].copy(),
    #             release_date=rand_job.entity.release_time,
    #             weight=rand_job.distributions["weight"].copy(),
    #             )
    #         new_rand_job.entity.duration = rand_job.entity.duration
    #         new_rand_job.entity.weight = rand_job.entity.weight
    #
    #     for rand_task in self.task_to_rand_task.values():
    #         job_idx = rand_task.entity.job_idx
    #         rand_job = None
    #         if job_idx is not None:
    #             job = new_model.jobs[job_idx]
    #             rand_job = new_model.job_to_rand_job[id(job)]
    #         _rand_task = new_model.add_task(
    #             duration=rand_task.distributions["duration"].copy(),
    #             rand_job=rand_job,
    #             )
    #         _rand_task.entity.duration = rand_task.entity.duration
    #
    #     for t1_idx, t2_idx in self.setup_times.keys():
    #         rand_task1 = new_model.task_to_rand_task[t1_idx]
    #         rand_task2 = new_model.task_to_rand_task[t2_idx]
    #         dist = self.rand_setup_times.distributions[t1_idx, t2_idx]
    #         new_model.add_setup_time(rand_task1, rand_task2, dist.copy())
    #
    #     return new_model

    @staticmethod
    def split_params(
        func: Callable, *args: Any, **kwargs: Any
    ) -> Tuple[Dict[str, int], Dict[str, DiscreteRV]]:
        """
        Split a function's arguments into constants and random variables.

        This function binds the provided arguments to a given function's
        parameters and separates them based on their type. Instances of
        `DiscreteRV` are stored in `rvs`, the rest in `constants`.

        TODO: Perhaps we want to store any object that inside it has a
            DiscreteRV, e.g., a list of DiscreteRVs. This for breaks and
            list of demands, for example.

        Parameters
        ----------
        func : Callable
            The function whose parameters are to be analyzed.
        *args : Any
            Positional arguments passed to the function.
        **kwargs : Any
            Keyword arguments passed to the function.

        Returns
        -------
        constants : dict of {str: Any except DiscreteRV}
            Map of parameter names to non-DiscreteRV values.
        rvs : dict of {str: DiscreteRV}
            Map of parameter names to DiscreteRV objects.
        """
        sig = inspect.signature(func)
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()

        constants: Dict[str, int] = {}
        rvs: Dict[str, DiscreteRV] = {}

        for name, value in bound.arguments.items():
            if isinstance(value, DiscreteRV):
                rvs[name] = value
            else:
                constants[name] = value

        return constants, rvs

    def add_job(
        self,
        weight: int | DiscreteRV = 1,
        release_date: int | DiscreteRV = 0,
        deadline: int | DiscreteRV = MAX_VALUE,
        due_date: int | DiscreteRV | None = None,
        *,
        name: str = "",
    ) -> RandomJob:
        """
        Adds a (random) job to the model. If a random variable is given, the
        job attribute will be set to its means cast to int initially.
        """
        constants, distributions = self.split_params(
            self.add_job,
            weight=weight,
            release_date=release_date,
            deadline=deadline,
            due_date=due_date,
            name=name,
        )
        means_distrs = {k: int(v.mean()) for k, v in distributions.items()}
        job = super().add_job(**constants, **means_distrs)
        rand_job = RandomJob(job, distributions)
        self.job_to_rand_job[id(job)] = rand_job
        return rand_job

    def set_mean_data(self):
        # TODO: Create doc strings and ensure it is consistent
        for rand_entity in self.all_random_entities:
            rand_entity.set_mean_values()

    def set_quantile_data(self, p: float = 0.5):
        for rand_entity in self.all_random_entities:
            rand_entity.set_quantiles(p)

    def set_random_data(self):
        for rand_entity in self.all_random_entities:
            rand_entity.set_random_values()

    def reset_rngs(self):
        for rand_entity in self.all_random_entities:
            rand_entity.reset_rngs()

    def solve(
        self,
        solver: str = "ortools",
        time_limit: float = float("inf"),
        display: bool = True,
        num_workers: int | None = None,
        initial_solution: Solution | None = None,
        fix_solution: Solution | None = None,
        exclude_solutions: list[Solution] | None = None,
        callback: object | None = None,
        **kwargs,
    ) -> Result:
        """
        Solves the problem data instance created by the model.

        It is a wrapper around `pyjobshop.solve.solve` to allow for callbacks
        and fixing of solutions for simulation purposes.

        Parameters
        ----------
        solver
            The solver to use. Either ``'ortools'`` (default) or
            ``'cpoptimizer'``.
        time_limit
            The time limit for the solver in seconds. Default ``float('inf')``.
        display
            Whether to display the solver output. Default ``True``.
        num_workers
            The number of workers to use for parallel solving. If not
            specified, the default of the selected solver is used, which is
            typically the number of available CPU cores.
        initial_solution
            An initial solution to start the solver from. Default is no
            solution.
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
        return solve(
            self.data(),
            solver,
            time_limit,
            display,
            num_workers,
            initial_solution,
            fix_solution,
            exclude_solutions,
            callback,
            **kwargs,
        )
