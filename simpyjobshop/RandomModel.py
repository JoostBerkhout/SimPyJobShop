import inspect
from typing import Any, Callable, Dict, Iterable, Tuple

from pyjobshop import (
    MAX_VALUE,
    Machine,
    Model,
    NonRenewable,
    Renewable,
    Result,
    Solution,
)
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

    TODO: See discussion below:

    Perhaps just keep track of

    self._random_entities: list[RandomEntity] = []

    which can contain RandomJob, RandomTask, etc.
    Then, similarly as Leon, we can introduce:

    self._rand_entity_id_to_idx: Dict[int, RandomEntity]

    which allows us to find a random entity.
    Then each set method can specify what entities need to be considered.
    For example,

    def set_mean_data(self, random_entities: list[RandomEntity]):
        for random_entity in random_entities:
            random_entity_idx = self._rand_entity_id_to_idx[random_entity]
            self._random_entities[random_entity_idx].set_mean_values()

    But note that will set all the random attributes of the RandomEntity to
    the same value. Perhaps we only want to do that for certain values? How
    do you deal with that? It seems that the concept of RandomEntity needs
    to be used on a more detail level:

    "Any attribute can be a RandomAttribute"

    Perhaps if we assume that attributes of classes can be random, we can use
    that in a generic way.

    """

    def __init__(self):
        super().__init__()
        self._random_jobs: list[RandomJob] = []
        self._random_tasks: list[RandomTask] = []
        self._random_setup_times: list[RandomSetupTime] = []

    def __eq__(self, other: object) -> bool:
        """
        Check if two RandomModel instances are equal.
        """
        if not isinstance(other, RandomModel):
            raise TypeError(f"Cannot compare RandomModel with {type(other)}.")
        if self._random_jobs != other._random_jobs:
            return False
        if self._random_tasks != other._random_tasks:
            return False
        if self._random_setup_times != other._random_setup_times:
            return False
        if self.jobs != other.jobs:
            return False
        if self.resources != other.resources:
            return False
        if self.tasks != other.tasks:
            return False
        if self.modes != other.modes:
            return False
        if self.constraints != other.constraints:
            return False
        if self.objective != other.objective:
            return False
        return True

    @property
    def all_random_entities(self) -> Iterable[RandomEntity]:
        """
        Returns an iterable of all random entities in the model.
        """
        return (
            self._random_jobs  # type: ignore[operator]
            + self._random_tasks  # type: ignore[operator]
            + self._random_setup_times  # type: ignore[operator]
        )

    def copy(self) -> "RandomModel":
        """
        Returns a deep copy of the RandomModel.
        """

        # TODO:
        #   The code from Model.from_data() shows how to add (and thus copy)
        #   all constant attributes. It is now used below in a testing section.
        #   Why do we need this copy function? It is mainly used for simulation
        #   purposes, where we want to create multiple instances of the same
        #   random model. So perhaps we can set random states instead of
        #   copying the model, so that all simulations use the same similar
        #   model. But this rules out parallel simulations...
        #   Is there a way of copying the constant without DRY?

        new_model = RandomModel()

        for rand_job in self._random_jobs:
            # Recreate the random job
            dists = rand_job.distributions
            copy_dists = {k: v.copy() for k, v in dists.items()}
            constants = rand_job.constants
            new_rand_job = new_model.add_job(**constants, **copy_dists)  # type: ignore[arg-type]

            # Copy over the current job attributes
            job = rand_job.entity
            new_job = new_rand_job.entity
            for attr in copy_dists.keys():
                _attr = "_" + attr
                attr_val = getattr(job, _attr)
                setattr(new_job, _attr, attr_val)

        # TODO: Implement copy of other random entities

        # for rand_task in self.task_to_rand_task.values():
        #     job_idx = rand_task.entity.job
        #     rand_job = None
        #     if job_idx is not None:
        #         job = new_model.jobs[job_idx]
        #         rand_job = new_model.job_to_rand_job[id(job)]
        #     _rand_task = new_model.add_task(
        #         duration=rand_task.distributions["duration"].copy(),
        #         rand_job=rand_job,
        #         )
        #     _rand_task.entity.duration = rand_task.entity.duration
        #
        # for t1_idx, t2_idx in self.setup_times.keys():
        #     rand_task1 = new_model.task_to_rand_task[t1_idx]
        #     rand_task2 = new_model.task_to_rand_task[t2_idx]
        #     dist = self.rand_setup_times.distributions[t1_idx, t2_idx]
        #     new_model.add_setup_time(rand_task1, rand_task2, dist.copy())

        # FOR TESTING
        # ===========

        # TODO: If this is the route -> remove entities below if they become
        #   random. Also, I do not like the DRY.

        for resource in self.resources:
            if isinstance(resource, Machine):
                new_model.add_machine(
                    resource.breaks,
                    resource.no_idle,
                    name=resource.name,
                )
            elif isinstance(resource, Renewable):
                new_model.add_renewable(
                    resource.capacity,
                    resource.breaks,
                    name=resource.name,
                )
            elif isinstance(resource, NonRenewable):
                new_model.add_non_renewable(
                    resource.capacity,
                    resource.breaks,
                    name=resource.name,
                )
            else:
                raise ValueError(f"Unknown resource type: {type(resource)}")

        for task in self.tasks:
            new_model.add_task(
                new_model.jobs[task.job] if task.job is not None else None,
                task.earliest_start,
                task.latest_start,
                task.earliest_end,
                task.latest_end,
                task.allow_idle,
                task.allow_breaks,
                task.optional,
                name=task.name,
            )

        for mode in self.modes:
            new_model.add_mode(
                new_model.tasks[mode.task],
                [new_model.resources[res] for res in mode.resources],
                mode.duration,
                mode.demands,
                name=mode.name,
            )

        resources = new_model.resources
        tasks = new_model.tasks

        for idx1, idx2, delay in self.constraints.start_before_start:
            new_model.add_start_before_start(tasks[idx1], tasks[idx2], delay)

        for idx1, idx2, delay in self.constraints.start_before_end:
            new_model.add_start_before_end(tasks[idx1], tasks[idx2], delay)

        for idx1, idx2, delay in self.constraints.end_before_start:
            new_model.add_end_before_start(tasks[idx1], tasks[idx2], delay)

        for idx1, idx2, delay in self.constraints.end_before_end:
            new_model.add_end_before_end(tasks[idx1], tasks[idx2], delay)

        for idx1, idx2 in self.constraints.identical_resources:
            new_model.add_identical_resources(tasks[idx1], tasks[idx2])

        for idx1, idx2 in self.constraints.different_resources:
            new_model.add_different_resources(tasks[idx1], tasks[idx2])

        for idx1, idx2 in self.constraints.consecutive:
            new_model.add_consecutive(tasks[idx1], tasks[idx2])

        for idcs in self.constraints.same_sequence:
            res_idx1, res_idx2, task_idcs1, task_idcs2 = idcs
            new_model.add_same_sequence(
                resources[res_idx1],
                resources[res_idx2],
                [tasks[idx] for idx in task_idcs1] if task_idcs1 else None,
                [tasks[idx] for idx in task_idcs2] if task_idcs2 else None,
            )

        for res_idx, idx1, idx2, duration in self.constraints.setup_times:
            new_model.add_setup_time(
                machine=resources[res_idx],  # type: ignore
                task1=tasks[idx1],
                task2=tasks[idx2],
                duration=duration,
            )

        for mode1, modes2 in self.constraints.mode_dependencies:
            new_model.add_mode_dependency(
                new_model.modes[mode1], [new_model.modes[m] for m in modes2]
            )

        for idcs, condition_idx in self.constraints.select_all_or_none:
            new_model.add_select_all_or_none(
                [tasks[idx] for idx in idcs],
                tasks[condition_idx] if condition_idx is not None else None,
            )

        for idcs, condition_idx in self.constraints.select_at_least_one:
            new_model.add_select_at_least_one(
                [tasks[idx] for idx in idcs],
                tasks[condition_idx] if condition_idx is not None else None,
            )

        for idcs, condition_idx in self.constraints.select_exactly_one:
            new_model.add_select_exactly_one(
                [tasks[idx] for idx in idcs],
                tasks[condition_idx] if condition_idx is not None else None,
            )

        new_model.set_objective(
            weight_makespan=self.objective.weight_makespan,
            weight_tardy_jobs=self.objective.weight_tardy_jobs,
            weight_total_tardiness=self.objective.weight_total_tardiness,
            weight_total_flow_time=self.objective.weight_total_flow_time,
            weight_total_earliness=self.objective.weight_total_earliness,
            weight_max_tardiness=self.objective.weight_max_tardiness,
            weight_total_setup_time=self.objective.weight_total_setup_time,
        )

        # END TESTING
        # ===========

        return new_model

    @staticmethod
    def split_params(
        func: Callable, *args: Any, **kwargs: Any
    ) -> Tuple[Dict[str, int | str], Dict[str, DiscreteRV]]:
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
        func
            The function whose parameters are to be analyzed.
        *args
            Positional arguments passed to the function.
        **kwargs
            Keyword arguments passed to the function.

        Returns
        -------
        constants
            Map of parameter names to non-DiscreteRV values.
        rvs
            Map of parameter names to DiscreteRV objects.
        """
        sig = inspect.signature(func)
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()

        constants: Dict[str, int | str] = {}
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
        rand_job = RandomJob(job, distributions, constants)
        self._random_jobs.append(rand_job)
        return rand_job

    def set_mean_data(self):
        """
        Sets all model's random attributes to their int-casted mean values.
        """
        for rand_entity in self.all_random_entities:
            rand_entity.set_mean_values()

    def set_quantile_data(self, p: float = 0.5):
        """
        Sets all model's random attributes to their int-casted p-quantiles.
        """
        for rand_entity in self.all_random_entities:
            rand_entity.set_quantiles(p)

    def set_random_data(self):
        """
        Sets all model's random attributes to their random samples.
        """
        for rand_entity in self.all_random_entities:
            rand_entity.set_random_values()

    def reset_rngs(self):
        """
        Resets all model's random attributes' random number generators.
        """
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
