import inspect
from collections.abc import Iterable
from functools import wraps
from typing import Any, Callable, Dict, Sequence, TypeVar

from pyjobshop import (
    MAX_VALUE,
    Job,
    Machine,
    Mode,
    Model,
    NonRenewable,
    Renewable,
    Result,
    Solution,
    Task,
)
from pyjobshop.ProblemData import (
    EndBeforeEnd,
    EndBeforeStart,
    Resource,
    SetupTime,
    StartBeforeEnd,
    StartBeforeStart,
)
from simpyjobshop.DiscreteRV import DiscreteRV
from simpyjobshop.RandomParams import RandomParams
from simpyjobshop.solve import solve

T = TypeVar("T")  # Represents a PyJobShop object type
S = TypeVar("S")  # Generic type: input type must match output type


class RandomModel(Model):
    """
    Extension of PyJobShop Model to support random job, task, and setup times.

    TODO: Maybe use the same names as PyJobShop originally: easy to use but
        perhaps confusing.
    """

    def __init__(self):
        super().__init__()
        self._random_params = RandomParams()

    def __eq__(self, other: object) -> bool:
        """
        Check if two RandomModel instances are equal.
        """
        if not isinstance(other, RandomModel):
            raise TypeError(f"Cannot compare RandomModel with {type(other)}.")
        if not self._pyjobshop_entities_equal(other):
            return False
        if not self._random_params_equal(other):
            return False
        return True

    def copy(self) -> "RandomModel":
        """
        Returns a deep copy of the RandomModel.

        TODO: Can DRY below be removed?
        """

        new_model = RandomModel()
        new_params = new_model._random_params
        copy_params_rvs = self._random_params.copy_params_rvs

        for job in self.jobs:
            new_job = new_model.add_job(
                job.weight,
                job.release_date,
                job.deadline,
                job.due_date,
                name=job.name,
            )
            new_params.add_params_rvs(new_job, copy_params_rvs(job))

        for resource in self.resources:
            if isinstance(resource, Machine):
                new_resource = new_model.add_machine(
                    resource.breaks,
                    resource.no_idle,
                    name=resource.name,
                )
            elif isinstance(resource, Renewable):
                new_resource = new_model.add_renewable(
                    resource.capacity,
                    resource.breaks,
                    name=resource.name,
                )
            elif isinstance(resource, NonRenewable):
                new_resource = new_model.add_non_renewable(
                    resource.capacity,
                    resource.breaks,
                    name=resource.name,
                )
            else:
                raise ValueError(f"Unknown resource type: {type(resource)}")
            new_param_rvs = copy_params_rvs(resource)
            new_params.add_params_rvs(new_resource, new_param_rvs)

        for task in self.tasks:
            new_task = new_model.add_task(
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
            new_params.add_params_rvs(new_task, copy_params_rvs(task))

        for mode in self.modes:
            new_mode = new_model.add_mode(
                new_model.tasks[mode.task],
                [new_model.resources[res] for res in mode.resources],
                mode.duration,
                mode.demands,
                name=mode.name,
            )
            new_params.add_params_rvs(new_mode, copy_params_rvs(mode))

        resources = new_model.resources
        tasks = new_model.tasks
        m = new_model

        for sbs in self.constraints.start_before_start:
            idx1, idx2, delay = sbs
            new_sbs = m.add_start_before_start(tasks[idx1], tasks[idx2], delay)
            new_params.add_params_rvs(new_sbs, copy_params_rvs(sbs))

        for sbe in self.constraints.start_before_end:
            idx1, idx2, delay = sbe
            new_sbe = m.add_start_before_end(tasks[idx1], tasks[idx2], delay)
            new_params.add_params_rvs(new_sbe, copy_params_rvs(sbe))

        for ebs in self.constraints.end_before_start:
            idx1, idx2, delay = ebs
            new_ebs = m.add_end_before_start(tasks[idx1], tasks[idx2], delay)
            new_params.add_params_rvs(new_ebs, copy_params_rvs(ebs))

        for ebe in self.constraints.end_before_end:
            idx1, idx2, delay = ebe
            new_ebe = m.add_end_before_end(tasks[idx1], tasks[idx2], delay)
            new_params.add_params_rvs(new_ebe, copy_params_rvs(ebe))

        for ir in self.constraints.identical_resources:
            idx1, idx2 = ir
            new_ir = m.add_identical_resources(tasks[idx1], tasks[idx2])
            new_params.add_params_rvs(new_ir, copy_params_rvs(ir))

        for dr in self.constraints.different_resources:
            idx1, idx2 = dr
            new_dr = m.add_different_resources(tasks[idx1], tasks[idx2])
            new_params.add_params_rvs(new_dr, copy_params_rvs(dr))

        for con in self.constraints.consecutive:
            idx1, idx2 = con
            new_con = m.add_consecutive(tasks[idx1], tasks[idx2])
            new_params.add_params_rvs(new_con, copy_params_rvs(con))

        for sseq in self.constraints.same_sequence:
            res_idx1, res_idx2, task_idcs1, task_idcs2 = sseq
            new_sseq = new_model.add_same_sequence(
                resources[res_idx1],
                resources[res_idx2],
                [tasks[idx] for idx in task_idcs1] if task_idcs1 else None,
                [tasks[idx] for idx in task_idcs2] if task_idcs2 else None,
            )
            new_params.add_params_rvs(new_sseq, copy_params_rvs(sseq))

        for setup in self.constraints.setup_times:
            res_idx, idx1, idx2, duration = setup
            new_setup = new_model.add_setup_time(
                machine=resources[res_idx],  # type: ignore
                task1=tasks[idx1],
                task2=tasks[idx2],
                duration=duration,
            )
            new_params.add_params_rvs(new_setup, copy_params_rvs(setup))

        for md in self.constraints.mode_dependencies:
            mode1, modes2 = md
            new_md = new_model.add_mode_dependency(
                new_model.modes[mode1], [new_model.modes[m] for m in modes2]
            )
            new_params.add_params_rvs(new_md, copy_params_rvs(md))

        for saon in self.constraints.select_all_or_none:
            task_idcs, condition_idx = saon
            new_saon = new_model.add_select_all_or_none(
                [tasks[idx] for idx in task_idcs],
                tasks[condition_idx] if condition_idx is not None else None,
            )
            new_params.add_params_rvs(new_saon, copy_params_rvs(saon))

        for salo in self.constraints.select_at_least_one:
            task_idcs, condition_idx = salo
            new_salo = new_model.add_select_at_least_one(
                [tasks[idx] for idx in task_idcs],
                tasks[condition_idx] if condition_idx is not None else None,
            )
            new_params.add_params_rvs(new_salo, copy_params_rvs(salo))

        for seo in self.constraints.select_exactly_one:
            task_idcs, condition_idx = seo
            new_seo = new_model.add_select_exactly_one(
                [tasks[idx] for idx in task_idcs],
                tasks[condition_idx] if condition_idx is not None else None,
            )
            new_params.add_params_rvs(new_seo, copy_params_rvs(seo))

        new_model.set_objective(
            weight_makespan=self.objective.weight_makespan,
            weight_tardy_jobs=self.objective.weight_tardy_jobs,
            weight_total_tardiness=self.objective.weight_total_tardiness,
            weight_total_flow_time=self.objective.weight_total_flow_time,
            weight_total_earliness=self.objective.weight_total_earliness,
            weight_max_tardiness=self.objective.weight_max_tardiness,
            weight_total_setup_time=self.objective.weight_total_setup_time,
        )

        return new_model

    @staticmethod
    def _with_means_and_store_rvs(method_name: str):
        """
        Decorator to call a PyJobShop method (e.g., add_job, add_task) with
        DiscreteRVs replaced by their means and storing the DiscreteRVs.

        Parameters
        ----------
        method_name : str
            Name of the PyJobShop/superclass method to call.

        Returns
        -------
        decorator : function
            Decorator that can be applied to instance methods. The decorated
            method should have its signature compatible with a PyJobShop method
            and return a PyJobShop object.
        """

        def decorator(fun):
            @wraps(fun)
            def wrapper(self, *args, **kwargs):
                super_instance = super(type(self), self)
                method = getattr(super_instance, method_name)
                all_kwargs = self._map_args_to_kwargs(method, *args, **kwargs)
                return self._call_fun_with_means_and_store_rvs(
                    method, **all_kwargs
                )

            return wrapper

        return decorator

    @_with_means_and_store_rvs("add_job")
    def add_job(
        self,
        weight: int | DiscreteRV = 1,
        release_date: int | DiscreteRV = 0,
        deadline: int | DiscreteRV = MAX_VALUE,
        due_date: int | DiscreteRV | None = None,
        *,
        name: str = "",
    ) -> Job:
        """
        Add a job to the model. Any DiscreteRV parameter is initialized with
        its mean.
        """
        pass

    @_with_means_and_store_rvs("add_task")
    def add_task(
        self,
        job: Job | None = None,
        earliest_start: int | DiscreteRV = 0,
        latest_start: int | DiscreteRV = MAX_VALUE,
        earliest_end: int | DiscreteRV = 0,
        latest_end: int | DiscreteRV = MAX_VALUE,
        allow_idle: bool = False,
        allow_breaks: bool = False,
        optional: bool = False,
        *,
        name: str = "",
    ) -> Task:
        """
        Adds a task to the model. Any DiscreteRV parameter is initialized with
        its mean.
        TODO: Creates possible infeasibilities in simulations? What to do
            then? Also, it may create a data validation error in PyJobShop
            if earliest_end > latest_end, for example.
        """
        pass

    @_with_means_and_store_rvs("add_machine")
    def add_machine(
        self,
        breaks: list[tuple[int | DiscreteRV, int | DiscreteRV]] | None = None,
        no_idle: bool = False,
        *,
        name: str = "",
    ) -> Machine:
        """
        Adds a machine to the model. Any DiscreteRV parameter is initialized
        with its mean.
        TODO: Perhaps handle nested DiscreteRV in two ways:
            list[DiscreteRV | int] (for mode.demands) and
            list[tuple[DiscreteRV | int, DiscreteRV | int]] (for machine
            breaks). Now it is done via a generic method.
        """
        pass

    @_with_means_and_store_rvs("add_renewable")
    def add_renewable(
        self,
        capacity: int | DiscreteRV,
        breaks: list[tuple[int | DiscreteRV, int | DiscreteRV]] | None = None,
        *,
        name: str = "",
    ) -> Renewable:
        """
        Adds a renewable resource to the model. Any DiscreteRV parameter is
        initialized with its mean.
        """
        pass

    @_with_means_and_store_rvs("add_non_renewable")
    def add_non_renewable(
        self,
        capacity: int | DiscreteRV,
        breaks: list[tuple[int | DiscreteRV, int | DiscreteRV]] | None = None,
        *,
        name: str = "",
    ) -> NonRenewable:
        """
        Adds a non-renewable resource to the model. Any DiscreteRV parameter is
        initialized with its mean.
        """
        pass

    @_with_means_and_store_rvs("add_mode")
    def add_mode(
        self,
        task: Task,
        resources: Resource | Sequence[Resource],
        duration: int | DiscreteRV,
        demands: int | DiscreteRV | list[int | DiscreteRV] | None = None,
        *,
        name: str = "",
    ) -> Mode:
        """
        Adds a processing mode to the model. Any DiscreteRV parameter is
        initialized with its mean.
        """
        pass

    @_with_means_and_store_rvs("add_start_before_start")
    def add_start_before_start(
        self,
        task1: Task,
        task2: Task,
        delay: int | DiscreteRV = 0,
    ) -> StartBeforeStart:
        """
        Adds a start-before-start constraint between two tasks. Any DiscreteRV
        parameter is initialized with its mean.
        """
        pass

    @_with_means_and_store_rvs("add_start_before_end")
    def add_start_before_end(
        self,
        task1: Task,
        task2: Task,
        delay: int | DiscreteRV = 0,
    ) -> StartBeforeEnd:
        """
        Adds a start-before-end constraint between two tasks. Any DiscreteRV
        parameter is initialized with its mean.
        """
        pass

    @_with_means_and_store_rvs("add_end_before_start")
    def add_end_before_start(
        self,
        task1: Task,
        task2: Task,
        delay: int | DiscreteRV = 0,
    ) -> EndBeforeStart:
        """
        Adds an end-before-start constraint between two tasks. Any DiscreteRV
        parameter is initialized with its mean.
        """
        pass

    @_with_means_and_store_rvs("add_end_before_end")
    def add_end_before_end(
        self,
        task1: Task,
        task2: Task,
        delay: int | DiscreteRV = 0,
    ) -> EndBeforeEnd:
        """
        Adds an end-before-end constraint between two tasks. Any DiscreteRV
        parameter is initialized with its mean.
        """
        pass

    @_with_means_and_store_rvs("add_setup_time")
    def add_setup_time(
        self,
        machine: Machine,
        task1: Task,
        task2: Task,
        duration: int | DiscreteRV,
    ) -> SetupTime:
        """
        Adds a setup time constraint between two tasks on a machine. Any
        DiscreteRV parameter is initialized with its mean.
        """
        pass

    def set_random_data(self):
        """
        Sets all model's random parameters to their random samples.
        """
        self._random_params.set_random_values()

    def set_mean_data(self):
        """
        Sets all model's random parameters to their int-casted mean values.
        """
        self._random_params.set_mean_values()

    def set_quantile_data(self, p: float = 0.5):
        """
        Sets all model's random parameters to their int-casted p-quantiles.
        """
        self._random_params.set_quantiles(p)

    def reset_rngs(self):
        """
        Resets all model's random parameters' random number generators.
        """
        self._random_params.reset_rngs()

    def set_param_to_mean(self, pyjobshop_obj: T, param_name: str):
        """
        Sets specific parameter of PyJobShop object to its mean value.

        Parameters
        ----------
        pyjobshop_obj : T
            The PyJobShop object whose parameter is to be set.
        param_name : str
            The name of the parameter to set to its mean value.
        """
        self._random_params.set_param_to_mean(pyjobshop_obj, param_name)

    def set_param_to_quantile(
        self, pyjobshop_obj: T, param_name: str, p: float = 0.5
    ):
        """
        Sets specific parameter of PyJobShop object to its p-quantile value.

        Parameters
        ----------
        pyjobshop_obj : T
            The PyJobShop object whose parameter is to be set.
        param_name : str
            The name of the parameter to set to its p-quantile value.
        p : float
            The quantile to set the parameter to (between 0 and 1).
        """
        self._random_params.set_param_to_quantile(pyjobshop_obj, param_name, p)

    def set_param_to_random(self, pyjobshop_obj: T, param_name: str):
        """
        Sets specific parameter of PyJobShop object to a random sample.

        Parameters
        ----------
        pyjobshop_obj : T
            The PyJobShop object whose parameter is to be set.
        param_name : str
            The name of the parameter to set to a random value.
        """
        self._random_params.set_param_to_random(pyjobshop_obj, param_name)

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

    def _call_fun_with_means_and_store_rvs(
        self, fun: Callable[..., T], **kwargs
    ) -> T:
        """
        Call a function with kwargs where the rvs are replaced by their means
        and store the rvs together with a connection to the object that will
        be returned by the function.

        This function is a generic way of calling PyJobShop Model methods (like
        add_job, add_task, etc.) while storing any rvs/DiscreteRV arguments in
        the RandomParams store together with a connection to the PyJobShop
        object.

        Parameters
        ----------
        fun
            The function called with the (mean) kwargs and returns an object.
        kwargs
            Keyword arguments passed to the function.
        """

        means_kwargs = RandomModel._replace_rvs_with_means(kwargs)
        obj = fun(**means_kwargs)

        # Flatten the kwargs for uniformity
        flat_kwargs = self._flatten_iterables_in_kwargs(kwargs)
        flat_rvs = self._find_rvs_in_kwargs(flat_kwargs)

        # Store flatten rvs with the created object
        self._random_params.add_params_rvs(obj, flat_rvs)

        return obj

    @staticmethod
    def _replace_rvs_with_means(obj: Any) -> Any:
        """
        Recursively replace all DiscreteRV instances in a nested structure
        with their integer mean values, returning new dicts, lists, and
        tuples that reuse the original contained objects.

        This function walks through mappings, sequences, and tuples, replacing
        any DiscreteRV objects it finds with `int(obj.mean())`. All other
        objects are left unchanged.

        Parameters
        ----------
        obj : Any
            Input object which may contain DiscreteRV instances nested within
            lists, tuples, or dictionaries.

        Returns
        -------
        Any
            A new structure of the same type as `obj`, where each DiscreteRV
            is replaced by its mean value as an integer.
        """
        replace = RandomModel._replace_rvs_with_means

        if isinstance(obj, DiscreteRV):
            return int(obj.mean())

        elif isinstance(obj, dict):
            return {k: replace(v) for k, v in obj.items()}

        elif isinstance(obj, list):
            return [replace(x) for x in obj]

        elif isinstance(obj, tuple):
            return tuple(replace(x) for x in obj)

        return obj

    @staticmethod
    def _flatten_iterables_in_kwargs(kwargs: dict) -> dict:
        """
        Recursively flattens only iterable values in a kwargs dict.

        Returns
        -------
        dict
            Flat mapping of keys like "key[i][j]" -> value
            Only includes items from iterable values (non-iterable top-level
            entries are skipped).

        Notes
        -----
        - Strings and bytes are treated as atomic (not iterables).
        - Values are references to the original objects (no copies).
        - Empty iterables result in no entries.
        """
        flat = {}

        def _walk(subobj, path):
            is_iterable = isinstance(subobj, Iterable)
            is_no_str = not isinstance(subobj, str)
            if is_iterable and is_no_str:
                for idx, item in enumerate(subobj):
                    _walk(item, f"{path}[{idx}]")
            else:
                flat[path] = subobj

        for key, value in kwargs.items():
            _walk(value, key)

        return flat

    @staticmethod
    def _set_flatten_kwargs(
        kwargs: dict[str, Any], flatten_kwargs: dict[str, Any]
    ):
        """
        Sets the values in kwargs in-place according to flatten_kwargs.

        If a key in flatten_kwargs contains indices (like "key[i][j][k]"), it
        traverses the nested structure in kwargs to set the value at the
        correct position (so at kwargs[key][i][j][k] for the example).
        """

        for flat_key, value in flatten_kwargs.items():
            name, indices = RandomParams.parse_flat_param_name(flat_key)
            if indices:
                target = kwargs[name]
                RandomParams.set_nested_value(target, indices, value)
            else:
                kwargs[name] = value

    @staticmethod
    def _find_rvs_in_kwargs(kwargs: dict[str, Any]) -> Dict[str, DiscreteRV]:
        """
        Finds all rvs/DiscreteRV values in kwargs & returns them in a dict.

        Parameters
        ----------
        kwargs : dict
            Keyword arguments to search for DiscreteRV instances.

        Returns
        -------
        Dict[str, DiscreteRV]
            Map from parameter names to DiscreteRVs in kwargs.
        """
        return {k: v for k, v in kwargs.items() if isinstance(v, DiscreteRV)}

    @staticmethod
    def _map_args_to_kwargs(fun: Callable, *args, **kwargs) -> Dict[str, Any]:
        """
        Map positional arguments to parameter names of a function and merge
        with keyword arguments. Returns a single dict representing all
        arguments passed by the caller (excluding defaults not provided).

        Parameters
        ----------
        fun : Callable
            Function whose signature is used to map positional args.
        *args
            Positional arguments to be mapped.
        **kwargs
            Keyword arguments to merge with positional arguments.

        Returns
        -------
        Dict[str, Any]
            Dictionary mapping parameter names to values, including kwargs.
        """
        sig = inspect.signature(fun)
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()  # Perhaps optional depending on use case
        return bound.arguments

    def _pyjobshop_entities_equal(self, other: "RandomModel") -> bool:
        """
        Returns True if all PyJobShop entities are equal, False else.
        """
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

    def _random_params_equal(self, other: "RandomModel") -> bool:
        """
        Returns True if all RandomParams are equal, False else. Assumes
        that all PyJobShop entities are already equal, i.e.,
        self._pyjobshop_entities_equal() is called and has returned True.
        """
        pyjobshop_entity_attrs = [
            "jobs",
            "tasks",
            "resources",
            "modes",
            "constraints.start_before_start",
            "constraints.start_before_end",
            "constraints.end_before_start",
            "constraints.end_before_end",
            "constraints.setup_times",
        ]
        for entity_attr in pyjobshop_entity_attrs:
            entities1 = self.deep_getattr(self, entity_attr)
            entities2 = self.deep_getattr(other, entity_attr)
            for entity1, entity2 in zip(entities1, entities2, strict=True):
                rvs1 = self._random_params.get_params_rvs(entity1)
                rvs2 = other._random_params.get_params_rvs(entity2)
                if rvs1 != rvs2:
                    return False

        return True

    @staticmethod
    def deep_getattr(obj, attr_path: str):
        """
        Get nested attributes using a dotted path like 'a.b.c'.
        """
        for attr in attr_path.split("."):
            obj = getattr(obj, attr)
        return obj
