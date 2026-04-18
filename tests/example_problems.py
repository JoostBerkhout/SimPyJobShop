from pyjobshop import MAX_VALUE
from simpyjobshop import Bernoulli, CustomRV, DiscreteRV, Poisson
from simpyjobshop.RandomModel import RandomModel


def one_machine_with_setup(
    dur_task1: int = 1, dur_task2: int = 2
) -> RandomModel:
    """
    Returns a deterministic single machine scheduling model with setup times.
    """

    rand_model = RandomModel()
    job = rand_model.add_job()
    machine = rand_model.add_machine()
    tasks = [rand_model.add_task(job=job) for _ in range(2)]
    rand_model.add_mode(tasks[0], machine, dur_task1)
    rand_model.add_mode(tasks[1], machine, dur_task2)
    rand_model.add_setup_time(machine, tasks[1], tasks[0], 10)

    return rand_model


def two_machines_with_setup(
    dur_task1: int = 1, dur_task2: int = 2
) -> RandomModel:
    """
    Returns a deterministic two machine scheduling model.
    """

    rand_model = RandomModel()
    job = rand_model.add_job()
    machines = [rand_model.add_machine() for _ in range(2)]
    tasks = [rand_model.add_task(job=job) for _ in range(2)]
    rand_model.add_mode(tasks[0], machines[0], dur_task1)
    rand_model.add_mode(tasks[0], machines[1], 10)
    rand_model.add_mode(tasks[1], machines[0], dur_task2)
    rand_model.add_mode(tasks[1], machines[1], 20)
    rand_model.add_setup_time(machines[0], tasks[1], tasks[0], 10)
    rand_model.add_setup_time(machines[1], tasks[1], tasks[0], 10)

    return rand_model


def one_machine_optional_task(
    dur_task1: int = 1, dur_task2: int = 2
) -> RandomModel:
    """
    Returns a deterministic single machine scheduling model with optional task.
    """

    rand_model = RandomModel()
    job = rand_model.add_job()
    machine = rand_model.add_machine()
    task1 = rand_model.add_task(job=job, optional=True)
    task2 = rand_model.add_task(job=job)
    rand_model.add_mode(task1, machine, dur_task1)
    rand_model.add_mode(task2, machine, dur_task2)

    return rand_model


def one_random_machine(dur_task1: int = 1, dur_task2: int = 2) -> RandomModel:
    """
    Returns a single random machine scheduling model with setup times.
    """

    rand_model = RandomModel()
    job = rand_model.add_job()
    machine = rand_model.add_machine()
    tasks = [rand_model.add_task(job=job) for _ in range(2)]

    rv_dur_task1 = CustomRV([dur_task1, dur_task1 + 1], [0.5, 0.5])
    rand_model.add_mode(tasks[0], machine, rv_dur_task1)
    rand_model.add_mode(tasks[1], machine, dur_task2)
    rand_model.add_setup_time(machine, tasks[1], tasks[0], 10)

    return rand_model


def one_random_machine_one_job(dur_task: int = 1) -> RandomModel:
    """
    Returns a single random machine scheduling model with one job.
    """

    rand_model = RandomModel()
    job = rand_model.add_job()
    machine = rand_model.add_machine()
    task = rand_model.add_task(job=job)

    rv_dur_task = CustomRV([dur_task, dur_task + 1], [0.5, 0.5])
    rand_model.add_mode(task, machine, rv_dur_task)

    return rand_model


def one_random_machine_for_saa() -> RandomModel:
    """
    Returns a single random machine scheduling model with setup time.
    We know the first samples for duration task2 are 3, 2 and 2.

    TODO: Perhaps make generic one_random_machine() with params?
    """

    rand_model = RandomModel()
    job1 = rand_model.add_job(due_date=MAX_VALUE)
    job2 = rand_model.add_job(due_date=3)
    machine = rand_model.add_machine()
    task1 = rand_model.add_task(job=job1)
    task2 = rand_model.add_task(job=job2)

    dur_task1 = 1
    rand_model.add_mode(task1, machine, dur_task1)
    rv_dur_task2 = CustomRV([2, 2 + 1], [0.5, 0.5])
    rand_model.add_mode(task2, machine, rv_dur_task2)
    rand_model.add_setup_time(machine, task2, task1, 1)

    rand_model.set_objective(
        weight_total_flow_time=1,
        weight_total_tardiness=6,
    )

    return rand_model


def euro_25_example() -> RandomModel:
    """
    Example problem used in the presentation of Euro 2025 conference.
    """

    # Create random model
    rand_model = RandomModel()
    rand_model.set_objective(
        weight_total_flow_time=1, weight_total_tardiness=100
    )
    jobs = [rand_model.add_job(due_date=4) for _ in range(3)]
    machines = [rand_model.add_machine() for _ in range(2)]
    tasks = [rand_model.add_task(job=job) for job in jobs]
    rv_duration: DiscreteRV  # type hint

    # Add modes
    for task_idx, task in enumerate(tasks):
        for machine in machines:
            if task_idx == 1:
                rv_duration = Poisson(2)
            else:
                rv_duration = CustomRV([task_idx + 1], [1.0])
            rand_model.add_mode(task, machine, rv_duration)

    return rand_model


def two_machines_with_random_optional_task() -> RandomModel:
    """
    Returns a two machine scheduling model with a random optional task.
    """

    rand_model = RandomModel()
    rand_model.set_objective(weight_makespan=1, weight_total_tardiness=10)
    job = rand_model.add_job(due_date=2)
    machine1, machine2 = [rand_model.add_machine() for _ in range(2)]
    task1 = rand_model.add_task(job=job)
    optional_rv = Bernoulli(p=0.3, seed=42)  # first samples are 1, 0, 1, 0, 0
    task2 = rand_model.add_task(job=job, optional=optional_rv)
    rand_model.add_mode(task1, machine1, 2)
    rand_model.add_mode(task1, machine2, 1)
    rand_model.add_mode(task2, machine1, 3)
    rand_model.add_mode(task2, machine2, 2)

    return rand_model
