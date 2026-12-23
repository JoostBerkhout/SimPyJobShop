from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, List, Optional

from pyjobshop import (
    Job,
    Machine,
    Mode,
    Model,
    NonRenewable,
    Objective,
    Renewable,
    Result,
    Solution,
    Task,
)
from pyjobshop.ProblemData import Constraints, Resource

from . import solve
from .RandomModel import RandomModel

if TYPE_CHECKING:
    from simpyjobshop.simheuristics.SolutionCallback import (
        SolutionCallback,
    )


@dataclass
class ScenarioObjects:
    """
    Collected PyJobShop objects representing one deterministic scenario.

    A scenario is a deterministic snapshot of a RandomModel: jobs,
    resources, tasks, modes, and constraints added to this SAAModel.

    Attributes
    ----------
    jobs : list[Job]
        Jobs of the scenario.
    resources : list[Resource]
        Resources of the scenario.
    tasks : list[Task]
        Tasks of the scenario.
    modes : list[Mode]
        Modes of the scenario.
    """

    jobs: List[Job]
    resources: List[Resource]
    tasks: List[Task]
    modes: List[Mode]


class SAAModel(Model):
    """
    Deterministic Sample Average Approximation (SAA) model.

    This aggregates multiple deterministic scenarios sampled from a
    :class:`RandomModel` into one PyJobShop :class:`Model`. The first
    scenario added defines the core; subsequent scenarios are linked to the
    core to enforce identical relative decisions (mode choices and per-
    machine task sequence).

    Notes
    -----
    - Only non-random parameters are used; sampling occurs on the
      :class:`RandomModel` before copying into this deterministic model.
    - ``core_model_set`` indicates whether the core scenario has been added.
    """

    def __init__(self):
        super().__init__()
        # TODO: Perhaps store all scenarios
        # TODO: Perhaps init with rand_model and use throughout? I think this
        #    class is only meant to be called with one RandomModel anyway.
        self._core_scenario: Optional[ScenarioObjects] = None

    @property
    def core_model_set(self) -> bool:
        """Whether a core scenario has already been added."""
        return self._core_scenario is not None

    def set_objective(
        self,
        weight_makespan: int = 0,
        weight_tardy_jobs: int = 0,
        weight_total_tardiness: int = 0,
        weight_total_flow_time: int = 0,
        weight_total_earliness: int = 0,
        weight_max_tardiness: int = 0,
        weight_total_setup_time: int = 0,
    ) -> Objective:
        """
        Sets the objective function in this model.

        Parameters
        ----------
        weight_makespan : int
            Weight for makespan objective.
        weight_tardy_jobs : int
            Weight for tardy jobs objective.
        weight_total_tardiness : int
            Weight for total tardiness objective.
        weight_total_flow_time : int
            Weight for total flow time objective.
        weight_total_earliness : int
            Weight for total earliness objective.
        weight_max_tardiness : int
            Weight for max tardiness objective.
        weight_total_setup_time : int
            Weight for total setup time objective.

        Returns
        -------
        Objective
            The objective function.

        Raises
        ------
        NotImplementedError
            If makespan or max_tardiness weights are greater than 0.

        Notes
        -----
        Makespan and max_tardiness objectives are not supported in SAA
        models because they are not additive across scenarios. These
        objectives need to be calculated per scenario first before
        aggregation.

        TODO: Implement support for makespan and max_tardiness by
              computing these objectives per scenario and then
              aggregating the results appropriately.
        """
        if weight_makespan > 0:
            raise NotImplementedError(
                "Makespan objective is not supported in SAAModel. "
                "Makespan is not additive across scenarios and requires "
                "per-scenario calculation before aggregation."
            )
        if weight_max_tardiness > 0:
            raise NotImplementedError(
                "Max tardiness objective is not supported in SAAModel. "
                "Max tardiness is not additive across scenarios and "
                "requires per-scenario calculation before aggregation."
            )

        self._objective = Objective(
            weight_makespan=weight_makespan,
            weight_tardy_jobs=weight_tardy_jobs,
            weight_total_tardiness=weight_total_tardiness,
            weight_total_flow_time=weight_total_flow_time,
            weight_total_earliness=weight_total_earliness,
            weight_max_tardiness=weight_max_tardiness,
            weight_total_setup_time=weight_total_setup_time,
        )
        return self._objective

    def add_scenario_samples(self, rand_model: RandomModel, N: int):
        """
        Add N deterministic scenarios sampled from ``rand_model``.

        For each sample, ``rand_model.set_random_data()`` is called; then
        the scenario is appended via ``add_saa_scenario``.

        Parameters
        ----------
        rand_model : RandomModel
            Random model used to generate deterministic samples.
        N : int
            Number of samples to add.
        """
        for _ in range(N):
            rand_model.set_random_data()
            self.add_scenario(rand_model)

    def add_scenario(self, rand_model: RandomModel):
        """
        Append a deterministic scenario built from ``rand_model``.

        If no core exists, initialize the core; otherwise link this
        scenario to the existing core to enforce consistent relative
        decisions.

        Parameters
        ----------
        rand_model : RandomModel
            Random model with deterministic parameters set.
        """
        objects = self.build_and_add_scenario_objects(rand_model)
        if not self.core_model_set:
            self.initialize_core(objects, rand_model.objective)
        else:
            self.link_scenario_to_core(objects)

    def build_and_add_scenario_objects(
        self, rand_model: RandomModel
    ) -> ScenarioObjects:
        """
        Build and add PyJobShop objects and constraints for one scenario.

        Parameters
        ----------
        rand_model : RandomModel
            Random model with deterministic parameters set.

        Returns
        -------
        ScenarioObjects
            References to the created jobs, resources, tasks, and modes.
        """
        new_jobs = self._copy_jobs(rand_model.jobs)
        new_resources = self._copy_resources(rand_model.resources)
        new_tasks = self._copy_tasks(rand_model.tasks, new_jobs)
        new_modes = self._copy_modes(
            rand_model.modes, new_tasks, new_resources
        )

        self._copy_constraints(
            rand_model.constraints, new_tasks, new_resources, new_modes
        )

        return ScenarioObjects(
            jobs=new_jobs,
            resources=new_resources,
            tasks=new_tasks,
            modes=new_modes,
        )

    def initialize_core(self, objects: ScenarioObjects, objective: Objective):
        """
        Initialize the core scenario and set objective weights.

        Parameters
        ----------
        objects : ScenarioObjects
            Newly created scenario components in this model.
        objective : Objective
            Objective weights dataclass to set in this model.
        """
        self.set_objective(**asdict(objective))
        self._core_scenario = objects

    def link_scenario_to_core(self, objects: ScenarioObjects):
        """
        Link a new scenario to the existing core scenario.

        Enforces identical relative decisions via mode dependencies and
        same-sequence constraints.
        """
        core = self._core_scenario
        assert core is not None  # for mypy
        for mode1, mode2 in zip(core.modes, objects.modes, strict=False):
            self.add_mode_dependency(mode1, [mode2])
        for res1, res2 in zip(core.resources, objects.resources, strict=False):
            self.add_same_sequence(res1, res2)

    def solve(
        self,
        solver: str = "ortools",
        time_limit: float = float("inf"),
        display: bool = True,
        num_workers: int | None = None,
        initial_solution: Solution | None = None,
        exclude_solutions: list[Solution] | None = None,
        callback: "SolutionCallback | None" = None,
        **kwargs,
    ) -> Result:
        """
        Solves the problem data instance created by the model.

        It is a wrapper around `pyjobshop.solve.solve` to allow for excluding
        solutions and callbacks.

        TODO This is just a copy of RandomModel.solve(), perhaps refactor?

        Parameters
        ----------
        solver
            The solver to use. Either ``'ortools'`` (default) or
            ``'cpoptimizer'``.
        time_limit
            The time limit for the solver in seconds. Default ``float('inf')``.
        display
            Whether to display the solver output. Default ``True``.
            TODO: Default to False?
        num_workers
            The number of workers to use for parallel solving. If not
            specified, the default of the selected solver is used, which is
            typically the number of available CPU cores.
        initial_solution
            An initial solution to start the solver from. Default is no
            solution.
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
            exclude_solutions,
            callback,
            **kwargs,
        )

    def _copy_jobs(self, jobs: List[Job]) -> List[Job]:
        """
        Copy jobs from the source model to this model.

        Parameters
        ----------
        jobs : List[Job]
            Jobs to copy from the source model.

        Returns
        -------
        List[Job]
            Newly created jobs in this model.
        """
        new_jobs: List[Job] = []
        for job in jobs:
            new_job = self.add_job(
                weight=job.weight,
                release_date=job.release_date,
                deadline=job.deadline,
                due_date=job.due_date,
                name=job.name,
            )
            new_jobs.append(new_job)
        return new_jobs

    def _copy_resources(self, resources: List[Resource]) -> List[Resource]:
        """
        Copy resources from the source model to this model.

        Parameters
        ----------
        resources : List[Resource]
            Resources to copy from the source model.

        Returns
        -------
        List[Resource]
            Newly created resources in this model.
        """
        new_resources: List[Resource] = []
        for res in resources:
            new_res = self._copy_single_resource(res)
            new_resources.append(new_res)
        return new_resources

    def _copy_single_resource(self, resource: Resource) -> Resource:
        """
        Copy a single resource to this model.

        Parameters
        ----------
        resource : Resource
            Resource to copy.

        Returns
        -------
        Resource
            Newly created resource in this model.

        Raises
        ------
        ValueError
            If the resource type is unknown.
        """
        if isinstance(resource, Machine):
            return self.add_machine(
                breaks=resource.breaks,
                no_idle=resource.no_idle,
                name=resource.name,
            )
        elif isinstance(resource, Renewable):
            return self.add_renewable(
                capacity=resource.capacity,
                breaks=resource.breaks,
                name=resource.name,
            )  # type: ignore[attr-defined]
        elif isinstance(resource, NonRenewable):
            return self.add_non_renewable(
                capacity=resource.capacity,
                breaks=resource.breaks,
                name=resource.name,
            )  # type: ignore[attr-defined]
        else:
            raise ValueError(f"Unknown resource type: {type(resource)}")

    def _copy_tasks(
        self, tasks: List[Task], new_jobs: List[Job]
    ) -> List[Task]:
        """
        Copy tasks from the source model to this model.

        Parameters
        ----------
        tasks : List[Task]
            Tasks to copy from the source model.
        new_jobs : List[Job]
            Newly created jobs in this model for task-to-job mapping.

        Returns
        -------
        List[Task]
            Newly created tasks in this model.
        """
        new_tasks: List[Task] = []
        for task in tasks:
            new_task = self.add_task(
                job=new_jobs[task.job] if task.job is not None else None,
                earliest_start=task.earliest_start,
                latest_start=task.latest_start,
                earliest_end=task.earliest_end,
                latest_end=task.latest_end,
                allow_idle=task.allow_idle,
                allow_breaks=task.allow_breaks,
                optional=task.optional,
                name=task.name,
            )
            new_tasks.append(new_task)
        return new_tasks

    def _copy_modes(
        self,
        modes: List[Mode],
        new_tasks: List[Task],
        new_resources: List[Resource],
    ) -> List[Mode]:
        """
        Copy modes from the source model to this model.

        Parameters
        ----------
        modes : List[Mode]
            Modes to copy from the source model.
        new_tasks : List[Task]
            Newly created tasks in this model for mode-to-task mapping.
        new_resources : List[Resource]
            Newly created resources in this model for mode resource mapping.

        Returns
        -------
        List[Mode]
            Newly created modes in this model.
        """
        new_modes: List[Mode] = []
        for mode in modes:
            new_mode = self.add_mode(
                task=new_tasks[mode.task],
                resources=[new_resources[r] for r in mode.resources],
                duration=mode.duration,
                demands=mode.demands,
                name=mode.name,
            )
            new_modes.append(new_mode)
        return new_modes

    def _copy_constraints(
        self,
        constraints: Constraints,
        new_tasks: List[Task],
        new_resources: List[Resource],
        new_modes: List[Mode],
    ):
        """
        Copy all constraints from the source model to this model.

        Parameters
        ----------
        constraints : Constraints
            Constraints object from the source RandomModel.
        new_tasks : List[Task]
            Newly created tasks in this model for constraint mapping.
        new_resources : List[Resource]
            Newly created resources in this model for constraint mapping.
        new_modes : List[Mode]
            Newly created modes in this model for constraint mapping.
        """
        self._copy_temporal_constraints(constraints, new_tasks)
        self._copy_resource_constraints(constraints, new_tasks, new_resources)
        self._copy_mode_constraints(constraints, new_modes)
        self._copy_selection_constraints(constraints, new_tasks)

    def _copy_temporal_constraints(
        self, constraints: Constraints, new_tasks: List[Task]
    ):
        """
        Copy temporal (precedence) constraints.

        Parameters
        ----------
        constraints : Constraints
            Constraints object from the source RandomModel.
        new_tasks : List[Task]
            Newly created tasks in this model.
        """
        for idx1, idx2, delay in constraints.start_before_start:
            self.add_start_before_start(
                new_tasks[idx1], new_tasks[idx2], delay
            )

        for idx1, idx2, delay in constraints.start_before_end:
            self.add_start_before_end(new_tasks[idx1], new_tasks[idx2], delay)

        for idx1, idx2, delay in constraints.end_before_start:
            self.add_end_before_start(new_tasks[idx1], new_tasks[idx2], delay)

        for idx1, idx2, delay in constraints.end_before_end:
            self.add_end_before_end(new_tasks[idx1], new_tasks[idx2], delay)

    def _copy_resource_constraints(
        self,
        constraints: Constraints,
        new_tasks: List[Task],
        new_resources: List[Resource],
    ):
        """
        Copy resource-related constraints.

        Parameters
        ----------
        constraints : Constraints
            Constraints object from the source RandomModel.
        new_tasks : List[Task]
            Newly created tasks in this model.
        new_resources : List[Resource]
            Newly created resources in this model.
        """
        for idx1, idx2 in constraints.identical_resources:
            self.add_identical_resources(new_tasks[idx1], new_tasks[idx2])

        for idx1, idx2 in constraints.different_resources:
            self.add_different_resources(new_tasks[idx1], new_tasks[idx2])

        # TODO: I am wondering whether all scenarios need all constraints
        #   e.g., below I think only the core needs to specify this

        for idx1, idx2 in constraints.consecutive:
            self.add_consecutive(new_tasks[idx1], new_tasks[idx2])

        same_sequence_constr = constraints.same_sequence
        for res_idx1, res_idx2, task_idcs1, task_idcs2 in same_sequence_constr:
            self.add_same_sequence(
                new_resources[res_idx1],
                new_resources[res_idx2],
                [new_tasks[i] for i in task_idcs1] if task_idcs1 else None,
                [new_tasks[i] for i in task_idcs2] if task_idcs2 else None,
            )

        for res_idx, idx1, idx2, duration in constraints.setup_times:
            self.add_setup_time(
                machine=new_resources[res_idx],  # type: ignore[arg-type]
                task1=new_tasks[idx1],
                task2=new_tasks[idx2],
                duration=duration,
            )

    def _copy_mode_constraints(
        self, constraints: Constraints, new_modes: List[Mode]
    ):
        """
        Copy mode dependency constraints.

        Parameters
        ----------
        constraints : Constraints
            Constraints object from the source RandomModel.
        new_modes : List[Mode]
            Newly created modes in this model.
        """
        for mode1, modes2 in constraints.mode_dependencies:
            self.add_mode_dependency(
                new_modes[mode1], [new_modes[m] for m in modes2]
            )

    def _copy_selection_constraints(
        self, constraints: Constraints, new_tasks: List[Task]
    ):
        """
        Copy task selection constraints.

        Parameters
        ----------
        constraints : Constraints
            Constraints object from the source RandomModel.
        new_tasks : List[Task]
            Newly created tasks in this model.
        """
        for task_idcs, cond_idx in constraints.select_all_or_none:
            self.add_select_all_or_none(
                [new_tasks[idx] for idx in task_idcs],
                new_tasks[cond_idx] if cond_idx is not None else None,
            )

        for task_idcs, cond_idx in constraints.select_at_least_one:
            self.add_select_at_least_one(
                [new_tasks[idx] for idx in task_idcs],
                new_tasks[cond_idx] if cond_idx is not None else None,
            )

        for task_idcs, cond_idx in constraints.select_exactly_one:
            self.add_select_exactly_one(
                [new_tasks[idx] for idx in task_idcs],
                new_tasks[cond_idx] if cond_idx is not None else None,
            )
